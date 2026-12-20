// src/cache/ssd_store.cpp — Cross-platform 16 KiB-aligned Direct-I/O NVMe Prefix Cache
// (macOS F_NOCACHE + F_RDAHEAD=0 / Linux O_DIRECT + POSIX_FADV_DONTNEED fallback),
// BLAKE3 payload checksums, atomic temp+rename writes, and LRU quota eviction.

#include "armature/cache.hpp"
#include "platform/direct_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace armature::cache {

namespace {

inline constexpr uint32_t kTailChecksumTag      = 0xB3010002u;
inline constexpr uint64_t kMaxLeafSnapshotBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL; // 2 GiB safety cap

bool checked_align_up(uint64_t v, uint64_t a, uint64_t* out) noexcept {
    if (a == 0 || (a & (a - 1)) != 0) return false;
    const uint64_t mask = a - 1;
    if (v > std::numeric_limits<uint64_t>::max() - mask) return false;
    *out = (v + mask) & ~mask;
    return true;
}

struct FileEntry {
    std::string path;
    uint64_t    bytes     = 0;
    uint64_t    last_used = 0;
};

} // namespace

struct SsdStore::Impl {
    struct ConfigSnapshot {
        std::string      dir;
        uint64_t         max_bytes = 0;
        Hash256          build_fp{};
        KVPoolGeometry   geom{};
        SsdStoreIdentity identity{};
        uint16_t         family_id = 0;

        std::string page_path(const Hash256& h) const {
            return dir + "/" + hash_to_hex(h) + ".ips";
        }
        std::string leaf_path(const Hash256& h) const {
            return dir + "/" + hash_to_hex(h) + ".idt";
        }
    };

    std::string       dir;
    uint64_t          max_bytes = 0;
    Hash256           build_fp{};
    KVPoolGeometry    geom{};
    SsdStoreIdentity  identity{};
    uint16_t          family_id = 0;
    bool              opened    = false;

    mutable std::mutex                         mu;
    uint64_t                                   clock      = 0;
    uint64_t                                   disk_bytes = 0;
    std::unordered_map<std::string, FileEntry> index;

    mutable std::atomic<uint64_t> hits{0};
    mutable std::atomic<uint64_t> misses{0};
    mutable std::atomic<uint64_t> read_bytes{0};
    mutable std::atomic<uint64_t> write_bytes{0};
    mutable std::atomic<uint64_t> read_ns{0};
    std::atomic<uint64_t>         tmp_seq{0};

    bool snapshot_config(ConfigSnapshot* out) const {
        std::lock_guard<std::mutex> lk(mu);
        if (!opened) return false;
        out->dir       = dir;
        out->max_bytes = max_bytes;
        out->build_fp  = build_fp;
        out->geom      = geom;
        out->identity  = identity;
        out->family_id = family_id;
        return true;
    }

    void evict_if_needed_locked(uint64_t incoming_bytes) {
        if (max_bytes == 0) return;
        while ((incoming_bytes > max_bytes || disk_bytes > max_bytes - incoming_bytes) && !index.empty()) {
            auto victim = index.begin();
            for (auto it = index.begin(); it != index.end(); ++it) {
                if (it->second.last_used < victim->second.last_used) {
                    victim = it;
                }
            }
            std::error_code ec;
            std::filesystem::remove(victim->second.path, ec);
            if (disk_bytes >= victim->second.bytes) {
                disk_bytes -= victim->second.bytes;
            } else {
                disk_bytes = 0;
            }
            index.erase(victim);
        }
    }
};

SsdStore::SsdStore() : impl_(std::make_unique<Impl>()) {}
SsdStore::~SsdStore() { close(); }

Status SsdStore::open(const std::string& dir,
                      uint64_t max_bytes,
                      const Hash256& build_fp,
                      const KVPoolGeometry& geom,
                      const SsdStoreIdentity& identity,
                      uint32_t /*io_threads*/) {
    if (dir.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::open: empty dir");
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return Status::Err(ErrorCode::IoError, "SsdStore::open: create_directories failed: " + ec.message());
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->dir        = dir;
    impl_->max_bytes  = max_bytes;
    impl_->build_fp   = build_fp;
    impl_->geom       = geom;
    impl_->identity   = identity;
    impl_->family_id  = family_wire_id(identity.model_family);
    impl_->index.clear();
    impl_->disk_bytes = 0;
    impl_->clock      = 0;

    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string ext = entry.path().extension().string();
        if (ext != ".ips" && ext != ".idt") continue;
        const uint64_t sz = entry.file_size(ec);
        if (ec) continue;
        const std::string key = entry.path().filename().string();
        impl_->index[key] = FileEntry{entry.path().string(), sz, ++impl_->clock};
        impl_->disk_bytes += sz;
    }

    impl_->opened = true;
    return Status::Ok();
}

void SsdStore::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->opened = false;
    impl_->index.clear();
    impl_->disk_bytes = 0;
}

bool SsdStore::is_open() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->opened;
}

bool SsdStore::has_page(const Hash256& prefix_hash) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened) return false;
    return impl_->index.find(hash_to_hex(prefix_hash) + ".ips") != impl_->index.end();
}

Status SsdStore::write_page(const Hash256& prefix_hash, const void* aligned_payload, uint64_t bytes) {
    if (!aligned_payload || bytes == 0 || (bytes % kSsdFileAlign) != 0) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::write_page requires 16 KiB aligned non-zero bytes");
    }
    Impl::ConfigSnapshot cfg;
    if (!impl_->snapshot_config(&cfg)) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore is not open");
    }

    AlignedBuffer hdr_buf;
    if (Status st = AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf); !st.ok()) return st;
    std::memset(hdr_buf.ptr, 0, kSsdFileAlign);

    auto* h = reinterpret_cast<SsdGlobalPageHeader*>(hdr_buf.ptr);
    std::memcpy(h->magic, kSsdGlobalPageMagic, 4);
    h->format_version  = kSsdFormatVersionV2;
    h->page_tokens     = cfg.geom.page_tokens;
    h->kv_dtype        = static_cast<uint8_t>(cfg.geom.kv_dtype);
    h->num_full_layers = static_cast<uint8_t>(cfg.geom.spec.num_full_layers);
    h->model_family    = cfg.family_id;
    h->kv_heads        = cfg.geom.spec.num_kv_heads;
    h->head_dim        = cfg.geom.spec.head_dim;
    h->payload_bytes   = bytes;
    std::memcpy(h->build_fp, cfg.build_fp.data(), 32);
    std::memcpy(h->prefix_hash, prefix_hash.data(), 32);

    const Hash256 payload_csum = blake3_hash(aligned_payload, static_cast<size_t>(bytes));
    std::memcpy(h->padding, payload_csum.data(), 32);

    const std::string final_path = cfg.page_path(prefix_hash);
    const std::string tmp_path = final_path + ".tmp." + std::to_string(impl_->tmp_seq.fetch_add(1, std::memory_order_relaxed));

    platform::DirectFile f;
    if (Status st = platform::open_direct_write_create(tmp_path.c_str(), &f); !st.ok()) return st;
    if (Status st = platform::pwrite_all(f.fd, hdr_buf.ptr, kSsdFileAlign, 0); !st.ok()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return st;
    }
    if (Status st = platform::pwrite_all(f.fd, aligned_payload, bytes, kSsdFileAlign); !st.ok()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return st;
    }
    f.close();

    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return Status::Err(ErrorCode::IoError, "SsdStore::write_page rename failed");
    }

    const uint64_t total_sz = kSsdFileAlign + bytes;
    impl_->write_bytes.fetch_add(total_sz, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened || impl_->dir != cfg.dir) return Status::Ok();
    const std::string key = hash_to_hex(prefix_hash) + ".ips";
    auto it = impl_->index.find(key);
    if (it != impl_->index.end()) {
        if (impl_->disk_bytes >= it->second.bytes) impl_->disk_bytes -= it->second.bytes;
        impl_->index.erase(it);
    }
    impl_->evict_if_needed_locked(total_sz);
    impl_->index[key] = FileEntry{final_path, total_sz, ++impl_->clock};
    impl_->disk_bytes += total_sz;
    return Status::Ok();
}

Status SsdStore::read_page(const Hash256& prefix_hash, void* aligned_dst, uint64_t bytes) {
    if (!aligned_dst || bytes == 0 || (bytes % kSsdFileAlign) != 0) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::read_page requires 16 KiB aligned non-zero bytes");
    }
    Impl::ConfigSnapshot cfg;
    if (!impl_->snapshot_config(&cfg)) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore is not open");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::string path = cfg.page_path(prefix_hash);
    platform::DirectFile f;
    if (Status st = platform::open_direct_read(path.c_str(), &f); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    AlignedBuffer hdr_buf;
    if (Status st = AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf); !st.ok()) return st;
    if (Status st = platform::pread_all(f.fd, hdr_buf.ptr, kSsdFileAlign, 0); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    const auto* h = reinterpret_cast<const SsdGlobalPageHeader*>(hdr_buf.ptr);
    const bool ok =
        std::memcmp(h->magic, kSsdGlobalPageMagic, 4) == 0 &&
        h->format_version == kSsdFormatVersionV2 &&
        h->page_tokens == cfg.geom.page_tokens &&
        h->kv_dtype == static_cast<uint8_t>(cfg.geom.kv_dtype) &&
        h->num_full_layers == static_cast<uint8_t>(cfg.geom.spec.num_full_layers) &&
        h->model_family == cfg.family_id &&
        h->kv_heads == cfg.geom.spec.num_kv_heads &&
        h->head_dim == cfg.geom.spec.head_dim &&
        h->payload_bytes == bytes &&
        std::memcmp(h->build_fp, cfg.build_fp.data(), 32) == 0 &&
        std::memcmp(h->prefix_hash, prefix_hash.data(), 32) == 0;
    if (!ok) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return Status::Err(ErrorCode::FormatError, "SsdStore::read_page header mismatch");
    }

    if (Status st = platform::pread_all(f.fd, aligned_dst, bytes, kSsdFileAlign); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    const Hash256 actual_csum = blake3_hash(aligned_dst, static_cast<size_t>(bytes));
    if (std::memcmp(actual_csum.data(), h->padding, 32) != 0) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return Status::Err(ErrorCode::FormatError, "SsdStore::read_page BLAKE3 checksum mismatch");
    }

    const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
    impl_->hits.fetch_add(1, std::memory_order_relaxed);
    impl_->read_bytes.fetch_add(kSsdFileAlign + bytes, std::memory_order_relaxed);
    impl_->read_ns.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, dt)), std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened || impl_->dir != cfg.dir) return Status::Ok();
    auto it = impl_->index.find(hash_to_hex(prefix_hash) + ".ips");
    if (it != impl_->index.end()) it->second.last_used = ++impl_->clock;
    return Status::Ok();
}

bool SsdStore::has_leaf_snapshot(const Hash256& entry_hash) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened) return false;
    return impl_->index.find(hash_to_hex(entry_hash) + ".idt") != impl_->index.end();
}

Status SsdStore::write_leaf_snapshot(const RecurrentStateSnapshot& snap) {
    Impl::ConfigSnapshot cfg;
    if (!impl_->snapshot_config(&cfg)) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore is not open");
    }
    if (snap.prompt_len == 0 || snap.num_sections > kMaxSnapshotSections || !snap.payload.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::write_leaf_snapshot invalid snapshot");
    }
    uint64_t payload_bytes = 0;
    if (!checked_align_up(snap.payload.size, kSsdFileAlign, &payload_bytes) ||
        payload_bytes != snap.payload.size) {
        return Status::Err(ErrorCode::InvalidArgument, "snapshot payload must be 16 KiB aligned");
    }

    AlignedBuffer hdr_buf;
    if (Status st = AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf); !st.ok()) return st;
    std::memset(hdr_buf.ptr, 0, kSsdFileAlign);

    auto* h = reinterpret_cast<SsdLeafTailHeaderV2*>(hdr_buf.ptr);
    std::memcpy(h->magic, kSsdLeafTailMagic, 4);
    h->format_version = kSsdFormatVersionV2;
    h->prompt_len     = snap.prompt_len;
    h->model_family   = family_wire_id(snap.model_family.empty() ? cfg.identity.model_family : snap.model_family);
    h->layout_version = snap.layout_version;
    h->num_sections   = snap.num_sections;
    h->reserved_u32   = kTailChecksumTag;
    h->payload_bytes  = payload_bytes;
    std::memcpy(h->build_fp, cfg.build_fp.data(), 32);
    std::memcpy(h->entry_hash, snap.entry_hash.data(), 32);
    for (uint32_t i = 0; i < snap.num_sections; ++i) {
        h->sections[i] = snap.sections[i];
    }
    const Hash256 csum = blake3_hash(snap.payload.ptr, static_cast<size_t>(payload_bytes));
    std::memcpy(h->padding, csum.data(), 32);

    const std::string final_path = cfg.leaf_path(snap.entry_hash);
    const std::string tmp_path = final_path + ".tmp." + std::to_string(impl_->tmp_seq.fetch_add(1, std::memory_order_relaxed));

    platform::DirectFile f;
    if (Status st = platform::open_direct_write_create(tmp_path.c_str(), &f); !st.ok()) return st;
    if (Status st = platform::pwrite_all(f.fd, hdr_buf.ptr, kSsdFileAlign, 0); !st.ok()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return st;
    }
    if (Status st = platform::pwrite_all(f.fd, snap.payload.ptr, payload_bytes, kSsdFileAlign); !st.ok()) {
        f.close();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return st;
    }
    f.close();

    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return Status::Err(ErrorCode::IoError, "SsdStore::write_leaf_snapshot rename failed");
    }

    const uint64_t total_sz = kSsdFileAlign + payload_bytes;
    impl_->write_bytes.fetch_add(total_sz, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened || impl_->dir != cfg.dir) return Status::Ok();
    const std::string key = hash_to_hex(snap.entry_hash) + ".idt";
    auto it = impl_->index.find(key);
    if (it != impl_->index.end()) {
        if (impl_->disk_bytes >= it->second.bytes) impl_->disk_bytes -= it->second.bytes;
        impl_->index.erase(it);
    }
    impl_->evict_if_needed_locked(total_sz);
    impl_->index[key] = FileEntry{final_path, total_sz, ++impl_->clock};
    impl_->disk_bytes += total_sz;
    return Status::Ok();
}

Status SsdStore::read_leaf_snapshot(const Hash256& entry_hash, RecurrentStateSnapshot* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "SsdStore::read_leaf_snapshot out is null");
    Impl::ConfigSnapshot cfg;
    if (!impl_->snapshot_config(&cfg)) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore is not open");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::string path = cfg.leaf_path(entry_hash);
    platform::DirectFile f;
    if (Status st = platform::open_direct_read(path.c_str(), &f); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    uint64_t fsize = 0;
    if (Status st = platform::file_size(f.fd, &fsize); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }
    if (fsize < kSsdFileAlign) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return Status::Err(ErrorCode::FormatError, "SsdStore::read_leaf_snapshot file truncated");
    }
    const uint64_t file_payload = fsize - kSsdFileAlign;
    const uint64_t max_allowed =
        (cfg.max_bytes > 0) ? std::min<uint64_t>(cfg.max_bytes, kMaxLeafSnapshotBytes) : kMaxLeafSnapshotBytes;

    AlignedBuffer hdr_buf;
    if (Status st = AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf); !st.ok()) return st;
    if (Status st = platform::pread_all(f.fd, hdr_buf.ptr, kSsdFileAlign, 0); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    const auto* h = reinterpret_cast<const SsdLeafTailHeaderV2*>(hdr_buf.ptr);
    const bool ok =
        std::memcmp(h->magic, kSsdLeafTailMagic, 4) == 0 &&
        h->format_version == kSsdFormatVersionV2 &&
        h->prompt_len > 0 &&
        h->model_family == cfg.family_id &&
        h->layout_version == cfg.identity.layout_version &&
        h->num_sections <= kMaxSnapshotSections &&
        h->reserved_u32 == kTailChecksumTag &&
        h->payload_bytes > 0 &&
        (h->payload_bytes % kSsdFileAlign) == 0 &&
        h->payload_bytes <= max_allowed &&
        h->payload_bytes == file_payload &&
        std::memcmp(h->build_fp, cfg.build_fp.data(), 32) == 0 &&
        std::memcmp(h->entry_hash, entry_hash.data(), 32) == 0;
    if (!ok) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return Status::Err(ErrorCode::FormatError, "SsdStore::read_leaf_snapshot header mismatch");
    }

    AlignedBuffer payload;
    if (Status st = AlignedBuffer::allocate(h->payload_bytes, &payload); !st.ok()) return st;
    if (Status st = platform::pread_all(f.fd, payload.ptr, h->payload_bytes, kSsdFileAlign); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    const Hash256 csum = blake3_hash(payload.ptr, static_cast<size_t>(h->payload_bytes));
    if (std::memcmp(csum.data(), h->padding, 32) != 0) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return Status::Err(ErrorCode::FormatError, "SsdStore::read_leaf_snapshot BLAKE3 mismatch");
    }

    out->entry_hash     = entry_hash;
    out->build_fp       = cfg.build_fp;
    out->prompt_len     = h->prompt_len;
    out->model_family   = cfg.identity.model_family;
    out->layout_version = h->layout_version;
    out->num_sections   = h->num_sections;
    for (uint32_t i = 0; i < h->num_sections; ++i) {
        out->sections[i] = h->sections[i];
    }
    out->payload = std::move(payload);

    const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
    impl_->hits.fetch_add(1, std::memory_order_relaxed);
    impl_->read_bytes.fetch_add(kSsdFileAlign + h->payload_bytes, std::memory_order_relaxed);
    impl_->read_ns.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, dt)), std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened || impl_->dir != cfg.dir) return Status::Ok();
    auto it = impl_->index.find(hash_to_hex(entry_hash) + ".idt");
    if (it != impl_->index.end()) it->second.last_used = ++impl_->clock;
    return Status::Ok();
}

SsdStoreStats SsdStore::stats() const noexcept {
    SsdStoreStats s;
    s.hits        = impl_->hits.load(std::memory_order_relaxed);
    s.misses      = impl_->misses.load(std::memory_order_relaxed);
    s.read_bytes  = impl_->read_bytes.load(std::memory_order_relaxed);
    s.write_bytes = impl_->write_bytes.load(std::memory_order_relaxed);
    s.read_secs   = static_cast<double>(impl_->read_ns.load(std::memory_order_relaxed)) * 1e-9;
    std::lock_guard<std::mutex> lk(impl_->mu);
    s.disk_bytes = impl_->disk_bytes;
    return s;
}

} // namespace armature::cache
