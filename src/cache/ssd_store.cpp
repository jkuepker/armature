// src/cache/ssd_store.cpp — Cross-platform 16 KiB-aligned Direct-I/O NVMe Prefix Cache
// (macOS F_NOCACHE + F_RDAHEAD=0 / Linux O_DIRECT + POSIX_FADV_DONTNEED fallback),
// BLAKE3 payload checksums, atomic temp+rename writes, LRU quota eviction, validated tail-length index,
// parallel batch reads, and a bounded asynchronous writeback / priority-read worker pool.
//
// Hardening invariants (do not weaken):
//   * every read path fstat()s the file and caps `payload_bytes` BEFORE allocating the payload buffer;
//   * every size computation is overflow-checked in uint64_t;
//   * configuration is copied into a `ConfigSnapshot` under the lock and then used lock-free for I/O, so a
//     concurrent close()/open() can never tear a path or geometry mid-operation.

#include "armature/cache.hpp"
#include "platform/direct_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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
    uint64_t    bytes      = 0;
    uint64_t    last_used  = 0;
    uint32_t    prompt_len = 0; // leaf tails only (validated header value); 0 for pages
};

} // namespace

struct SsdStore::Impl {
    struct ConfigSnapshot {
        std::string      dir;
        uint64_t         max_bytes = 0;
        Hash256          build_fp{};
        KVPoolGeometry   geom{};
        SsdStoreIdentity identity{};
        uint16_t         family_id       = 0;
        bool             force_buffered  = false;

        std::string page_path(const Hash256& h) const { return dir + "/" + hash_to_hex(h) + ".ips"; }
        std::string leaf_path(const Hash256& h) const { return dir + "/" + hash_to_hex(h) + ".idt"; }
    };

    std::string       dir;
    uint64_t          max_bytes = 0;
    Hash256           build_fp{};
    KVPoolGeometry    geom{};
    SsdStoreIdentity  identity{};
    uint16_t          family_id = 0;
    uint32_t          io_threads = 4;
    bool              opened    = false;

    mutable std::mutex                         mu;
    uint64_t                                   clock      = 0;
    uint64_t                                   disk_bytes = 0;
    std::unordered_map<std::string, FileEntry> index;
    std::unordered_set<std::string>            claims;

    mutable std::atomic<uint64_t> hits{0};
    mutable std::atomic<uint64_t> misses{0};
    mutable std::atomic<uint64_t> read_bytes{0};
    mutable std::atomic<uint64_t> write_bytes{0};
    mutable std::atomic<uint64_t> read_ns{0};
    std::atomic<uint64_t>         tmp_seq{0};
    std::atomic<uint64_t>         writes_total{0};
    std::atomic<uint64_t>         evictions_total{0};
    std::atomic<uint64_t>         direct_opens{0};
    std::atomic<uint64_t>         buffered_opens{0};
    std::atomic<bool>             force_buffered{false};

    // ---- worker pools (read/priority + bounded async writer) -----------------------------------------
    struct Pool {
        std::mutex                        m;
        std::condition_variable           cv;
        std::deque<std::function<void()>> q;
        std::vector<std::thread>          threads;
        uint32_t                          active = 0;
        bool                              stop   = false;
    };
    Pool                       read_pool;
    Pool                       write_pool;
    mutable std::mutex         wmu;
    std::condition_variable    idle_cv;       // signalled when either pool may have become idle
    std::mutex                 idle_mu;
    uint64_t                   pending_write_bytes     = 0; // guarded by wmu
    uint64_t                   max_pending_write_bytes = SsdStore::kDefaultMaxPendingWriteBytes; // guarded by wmu
    std::atomic<uint64_t>      dropped_writes{0};
    std::atomic<bool>          workers_running{false};
    std::mutex                 lifecycle_mu; // serializes open()/close() worker start/stop

    static void pool_loop(Pool* p, Impl* self) {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(p->m);
                p->cv.wait(lk, [&] { return p->stop || !p->q.empty(); });
                if (p->q.empty()) {
                    if (p->stop) return;
                    continue;
                }
                job = std::move(p->q.front());
                p->q.pop_front();
                ++p->active;
            }
            try {
                if (job) job();
            } catch (...) {
                // A failing background job must never take the process down.
            }
            {
                std::lock_guard<std::mutex> lk(p->m);
                --p->active;
            }
            {
                std::lock_guard<std::mutex> lk(self->idle_mu);
            }
            self->idle_cv.notify_all();
        }
    }

    void start_workers(uint32_t n_read) {
        // Caller holds lifecycle_mu. Reset stop flags and spawn threads BEFORE advertising running.
        if (workers_running.load()) return;
        {
            std::lock_guard<std::mutex> lk(read_pool.m);
            read_pool.stop = false;
        }
        {
            std::lock_guard<std::mutex> lk(write_pool.m);
            write_pool.stop = false;
        }
        const uint32_t nr = std::max<uint32_t>(1u, n_read);
        for (uint32_t i = 0; i < nr; ++i) read_pool.threads.emplace_back(pool_loop, &read_pool, this);
        for (uint32_t i = 0; i < 2u; ++i) write_pool.threads.emplace_back(pool_loop, &write_pool, this);
        workers_running.store(true, std::memory_order_release);
    }

    bool pools_idle() {
        {
            std::lock_guard<std::mutex> lk(read_pool.m);
            if (!read_pool.q.empty() || read_pool.active != 0) return false;
        }
        {
            std::lock_guard<std::mutex> lk(write_pool.m);
            if (!write_pool.q.empty() || write_pool.active != 0) return false;
        }
        return true;
    }

    void flush() {
        std::unique_lock<std::mutex> lk(idle_mu);
        idle_cv.wait(lk, [&] { return !workers_running.load() || pools_idle(); });
    }

    // Drains queued jobs, then joins all workers. Idempotent.
    void stop_workers() {
        if (!workers_running.load()) return;
        flush();
        for (Pool* p : {&read_pool, &write_pool}) {
            {
                std::lock_guard<std::mutex> lk(p->m);
                p->stop = true;
            }
            p->cv.notify_all();
        }
        for (Pool* p : {&read_pool, &write_pool}) {
            for (auto& t : p->threads) {
                if (t.joinable()) t.join();
            }
            p->threads.clear();
        }
        {
            std::lock_guard<std::mutex> lk(wmu);
            pending_write_bytes = 0;
        }
        {
            // Publish under idle_mu so flush()'s predicate cannot miss the transition.
            std::lock_guard<std::mutex> lk(idle_mu);
            workers_running.store(false);
        }
        idle_cv.notify_all();
    }

    bool snapshot_config(ConfigSnapshot* out) const {
        std::lock_guard<std::mutex> lk(mu);
        if (!opened) return false;
        out->dir            = dir;
        out->max_bytes      = max_bytes;
        out->build_fp       = build_fp;
        out->geom           = geom;
        out->identity       = identity;
        out->family_id      = family_id;
        out->force_buffered = force_buffered.load(std::memory_order_relaxed);
        return true;
    }

    void count_open(const platform::DirectFile& f) {
        if (f.used_direct) direct_opens.fetch_add(1, std::memory_order_relaxed);
        else               buffered_opens.fetch_add(1, std::memory_order_relaxed);
    }

    void evict_if_needed_locked(uint64_t incoming_bytes) {
        if (max_bytes == 0) return;
        while ((incoming_bytes > max_bytes || disk_bytes > max_bytes - incoming_bytes) && !index.empty()) {
            auto victim = index.begin();
            for (auto it = index.begin(); it != index.end(); ++it) {
                if (it->second.last_used < victim->second.last_used) victim = it;
            }
            std::error_code ec;
            std::filesystem::remove(victim->second.path, ec);
            disk_bytes = (disk_bytes >= victim->second.bytes) ? (disk_bytes - victim->second.bytes) : 0;
            index.erase(victim);
            evictions_total.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Shared leaf-tail header validation. `entry_hash` may be null (open-time scan, hash taken from header).
    // `file_payload` is the real on-disk payload size (fstat), never trusted from the header.
    static bool leaf_header_ok(const SsdLeafTailHeaderV2* h,
                               const ConfigSnapshot& cfg,
                               uint64_t file_payload,
                               const Hash256* entry_hash) {
        const uint64_t max_allowed =
            (cfg.max_bytes > 0) ? std::min<uint64_t>(cfg.max_bytes, kMaxLeafSnapshotBytes) : kMaxLeafSnapshotBytes;
        return std::memcmp(h->magic, kSsdLeafTailMagic, 4) == 0 &&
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
               (entry_hash == nullptr || std::memcmp(h->entry_hash, entry_hash->data(), 32) == 0);
    }
};

SsdStore::SsdStore() : impl_(std::make_unique<Impl>()) {}
SsdStore::~SsdStore() { close(); }

Status SsdStore::open(const std::string& dir,
                      uint64_t max_bytes,
                      const Hash256& build_fp,
                      const KVPoolGeometry& geom,
                      const SsdStoreIdentity& identity,
                      uint32_t io_threads) {
    if (dir.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::open: empty dir");
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        return Status::Err(ErrorCode::IoError, "SsdStore::open: create_directories failed: " + ec.message());
    }

    std::lock_guard<std::mutex> life(impl_->lifecycle_mu);
    impl_->stop_workers(); // re-open: drain + join previous workers first

    Impl::ConfigSnapshot cfg;
    cfg.dir            = dir;
    cfg.max_bytes      = max_bytes;
    cfg.build_fp       = build_fp;
    cfg.geom           = geom;
    cfg.identity       = identity;
    cfg.family_id      = family_wire_id(identity.model_family);
    cfg.force_buffered = impl_->force_buffered.load(std::memory_order_relaxed);

    // Scan the directory WITHOUT holding the lock (tail headers are validated: 16 KiB header read each).
    std::unordered_map<std::string, FileEntry> index;
    uint64_t disk_bytes = 0;
    uint64_t clock      = 0;
    AlignedBuffer hdr_buf; // reused across all .idt header reads (allocated lazily once)
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        std::error_code fec;
        if (!entry.is_regular_file(fec)) continue;
        const std::string ext = entry.path().extension().string();
        if (ext != ".ips" && ext != ".idt") continue;
        const uint64_t sz = entry.file_size(fec);
        if (fec) continue;
        const std::string key = entry.path().filename().string();
        FileEntry fe{entry.path().string(), sz, ++clock, 0};

        if (ext == ".idt") {
            // Only index tails whose header validates against this build/family/layout; foreign or corrupt
            // tails stay on disk (quota-evictable) but are never advertised via tail_prompt_lengths().
            bool valid = false;
            if (sz > kSsdFileAlign) {
                platform::DirectFile f;
                if ((hdr_buf.valid() || AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf).ok()) &&
                    platform::open_direct_read(fe.path.c_str(), &f, cfg.force_buffered).ok()) {
                    uint64_t fsize = 0;
                    if (platform::file_size(f.fd, &fsize).ok() && fsize == sz &&
                        platform::pread_all(f.fd, hdr_buf.ptr, kSsdFileAlign, 0).ok()) {
                        const auto* h = reinterpret_cast<const SsdLeafTailHeaderV2*>(hdr_buf.ptr);
                        valid = Impl::leaf_header_ok(h, cfg, fsize - kSsdFileAlign, nullptr) &&
                                (key == hash_to_hex([&] {
                                     Hash256 eh{};
                                     std::memcpy(eh.data(), h->entry_hash, 32);
                                     return eh;
                                 }()) + ".idt");
                        if (valid) fe.prompt_len = h->prompt_len;
                    }
                }
            }
            (void)valid;
        }
        if (disk_bytes > std::numeric_limits<uint64_t>::max() - sz) continue; // overflow guard
        disk_bytes += sz;
        index[key] = std::move(fe);
    }

    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->dir        = dir;
        impl_->max_bytes  = max_bytes;
        impl_->build_fp   = build_fp;
        impl_->geom       = geom;
        impl_->identity   = identity;
        impl_->family_id  = cfg.family_id;
        impl_->io_threads = std::max<uint32_t>(1u, io_threads);
        impl_->index      = std::move(index);
        impl_->claims.clear();
        impl_->disk_bytes = disk_bytes;
        impl_->clock      = clock;
        impl_->opened     = true;
    }
    impl_->start_workers(impl_->io_threads);
    return Status::Ok();
}

void SsdStore::close() {
    std::lock_guard<std::mutex> life(impl_->lifecycle_mu);
    impl_->stop_workers(); // jobs may still use the store: drain BEFORE marking closed
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->opened = false;
    impl_->index.clear();
    impl_->claims.clear();
    impl_->disk_bytes = 0;
}

bool SsdStore::is_open() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->opened;
}

void SsdStore::set_force_buffered_io(bool force) noexcept {
    impl_->force_buffered.store(force, std::memory_order_relaxed);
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
    if (bytes > std::numeric_limits<uint64_t>::max() - kSsdFileAlign) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::write_page size overflow");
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
    if (Status st = platform::open_direct_write_create(tmp_path.c_str(), &f, cfg.force_buffered); !st.ok()) return st;
    impl_->count_open(f);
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
    impl_->writes_total.fetch_add(1, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened || impl_->dir != cfg.dir) return Status::Ok();
    const std::string key = hash_to_hex(prefix_hash) + ".ips";
    auto it = impl_->index.find(key);
    if (it != impl_->index.end()) {
        if (impl_->disk_bytes >= it->second.bytes) impl_->disk_bytes -= it->second.bytes;
        impl_->index.erase(it);
    }
    impl_->evict_if_needed_locked(total_sz);
    impl_->index[key] = FileEntry{final_path, total_sz, ++impl_->clock, 0};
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
    if (Status st = platform::open_direct_read(path.c_str(), &f, cfg.force_buffered); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }
    impl_->count_open(f);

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

Status SsdStore::read_pages_batch(const std::vector<Hash256>& prefix_hashes,
                                  const std::vector<void*>& aligned_dsts,
                                  uint64_t bytes_each,
                                  uint64_t* out_total_bytes_read,
                                  double* out_elapsed_ms) {
    if (out_total_bytes_read) *out_total_bytes_read = 0;
    if (out_elapsed_ms) *out_elapsed_ms = 0.0;
    if (prefix_hashes.size() != aligned_dsts.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::read_pages_batch hashes/dsts size mismatch");
    }
    if (prefix_hashes.empty()) return Status::Ok();
    if (bytes_each == 0 || (bytes_each % kSsdFileAlign) != 0) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::read_pages_batch requires 16 KiB aligned bytes_each");
    }
    uint32_t n_threads = 1;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->opened) return Status::Err(ErrorCode::InvalidArgument, "SsdStore is not open");
        n_threads = impl_->io_threads;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = prefix_hashes.size();
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> total{0};
    std::mutex err_mu;
    Status first_err = Status::Ok();

    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            Status st = read_page(prefix_hashes[i], aligned_dsts[i], bytes_each);
            if (st.ok()) {
                total.fetch_add(kSsdFileAlign + bytes_each, std::memory_order_relaxed);
            } else {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) first_err = std::move(st);
            }
        }
    };
    const size_t spawn = std::min<size_t>(n_threads, n);
    std::vector<std::thread> threads;
    threads.reserve(spawn > 0 ? spawn - 1 : 0);
    for (size_t i = 1; i < spawn; ++i) threads.emplace_back(worker);
    worker(); // caller participates
    for (auto& t : threads) t.join();

    if (out_total_bytes_read) *out_total_bytes_read = total.load(std::memory_order_relaxed);
    if (out_elapsed_ms) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return first_err;
}

bool SsdStore::has_leaf_snapshot(const Hash256& entry_hash) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened) return false;
    return impl_->index.find(hash_to_hex(entry_hash) + ".idt") != impl_->index.end();
}

std::vector<uint32_t> SsdStore::tail_prompt_lengths() const {
    std::vector<uint32_t> out;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened) return out;
    for (const auto& kv : impl_->index) {
        if (kv.second.prompt_len > 0) out.push_back(kv.second.prompt_len);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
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
    if (payload_bytes > kMaxLeafSnapshotBytes ||
        payload_bytes > std::numeric_limits<uint64_t>::max() - kSsdFileAlign) {
        return Status::Err(ErrorCode::InvalidArgument, "snapshot payload exceeds safety cap");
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
    if (Status st = platform::open_direct_write_create(tmp_path.c_str(), &f, cfg.force_buffered); !st.ok()) return st;
    impl_->count_open(f);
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
    impl_->writes_total.fetch_add(1, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened || impl_->dir != cfg.dir) return Status::Ok();
    const std::string key = hash_to_hex(snap.entry_hash) + ".idt";
    auto it = impl_->index.find(key);
    if (it != impl_->index.end()) {
        if (impl_->disk_bytes >= it->second.bytes) impl_->disk_bytes -= it->second.bytes;
        impl_->index.erase(it);
    }
    impl_->evict_if_needed_locked(total_sz);
    impl_->index[key] = FileEntry{final_path, total_sz, ++impl_->clock, snap.prompt_len};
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
    if (Status st = platform::open_direct_read(path.c_str(), &f, cfg.force_buffered); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }
    impl_->count_open(f);

    // fstat BEFORE any payload allocation: the header's payload_bytes is untrusted until it matches the file.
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

    AlignedBuffer hdr_buf;
    if (Status st = AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf); !st.ok()) return st;
    if (Status st = platform::pread_all(f.fd, hdr_buf.ptr, kSsdFileAlign, 0); !st.ok()) {
        impl_->misses.fetch_add(1, std::memory_order_relaxed);
        return st;
    }

    const auto* h = reinterpret_cast<const SsdLeafTailHeaderV2*>(hdr_buf.ptr);
    if (!Impl::leaf_header_ok(h, cfg, file_payload, &entry_hash)) {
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
    impl_->read_bytes.fetch_add(kSsdFileAlign + out->payload.size, std::memory_order_relaxed);
    impl_->read_ns.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, dt)), std::memory_order_relaxed);

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened || impl_->dir != cfg.dir) return Status::Ok();
    auto it = impl_->index.find(hash_to_hex(entry_hash) + ".idt");
    if (it != impl_->index.end()) it->second.last_used = ++impl_->clock;
    return Status::Ok();
}

bool SsdStore::try_claim_async_write(const Hash256& key) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->opened) return false;
    return impl_->claims.insert(hash_to_hex(key)).second;
}

void SsdStore::release_async_write_claim(const Hash256& key) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->claims.erase(hash_to_hex(key));
}

bool SsdStore::try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job) {
    if (!job) return false;
    if (!impl_->workers_running.load(std::memory_order_acquire)) {
        impl_->dropped_writes.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    Impl* self = impl_.get();
    auto wrapped = [self, payload_bytes, job = std::move(job)]() {
        // Release the pending-bytes reservation even if the job throws.
        struct Release {
            Impl* s; uint64_t b;
            ~Release() {
                std::lock_guard<std::mutex> lk(s->wmu);
                s->pending_write_bytes = (s->pending_write_bytes >= b) ? (s->pending_write_bytes - b) : 0;
            }
        } release{self, payload_bytes};
        job();
    };
    {
        // Lock order: write_pool.m -> wmu. The running/stop check, the cap check, the byte reservation and
        // the push happen atomically so a concurrent close()/open() cannot desynchronize the accounting.
        std::lock_guard<std::mutex> lk(impl_->write_pool.m);
        std::lock_guard<std::mutex> wl(impl_->wmu);
        const uint64_t cap = impl_->max_pending_write_bytes;
        if (!impl_->workers_running.load(std::memory_order_acquire) || impl_->write_pool.stop ||
            payload_bytes > cap || impl_->pending_write_bytes > cap - payload_bytes) {
            impl_->dropped_writes.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        impl_->pending_write_bytes += payload_bytes;
        impl_->write_pool.q.push_back(std::move(wrapped));
    }
    impl_->write_pool.cv.notify_one();
    return true;
}

void SsdStore::set_max_pending_write_bytes(uint64_t max_bytes) noexcept {
    std::lock_guard<std::mutex> lk(impl_->wmu);
    impl_->max_pending_write_bytes = max_bytes;
}

uint64_t SsdStore::max_pending_write_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->wmu);
    return impl_->max_pending_write_bytes;
}

uint64_t SsdStore::pending_write_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->wmu);
    return impl_->pending_write_bytes;
}

uint64_t SsdStore::dropped_writes_total() const noexcept {
    return impl_->dropped_writes.load(std::memory_order_relaxed);
}

void SsdStore::enqueue_priority_read(std::function<void()> job) {
    if (!job) return;
    if (!impl_->workers_running.load(std::memory_order_acquire)) {
        job(); // no pool (store closed): run inline so the caller's continuation is never lost
        return;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->read_pool.m);
        if (impl_->read_pool.stop) {
            // Pool is shutting down: fall through to inline execution below.
        } else {
            impl_->read_pool.q.push_front(std::move(job));
            impl_->read_pool.cv.notify_one();
            return;
        }
    }
    job();
}

void SsdStore::flush_pending() {
    impl_->flush();
}

SsdStoreStats SsdStore::stats() const noexcept {
    SsdStoreStats s;
    s.hits                    = impl_->hits.load(std::memory_order_relaxed);
    s.misses                  = impl_->misses.load(std::memory_order_relaxed);
    s.read_bytes              = impl_->read_bytes.load(std::memory_order_relaxed);
    s.write_bytes             = impl_->write_bytes.load(std::memory_order_relaxed);
    s.read_secs               = static_cast<double>(impl_->read_ns.load(std::memory_order_relaxed)) * 1e-9;
    s.writes_total            = impl_->writes_total.load(std::memory_order_relaxed);
    s.evictions_total         = impl_->evictions_total.load(std::memory_order_relaxed);
    s.dropped_writes_total    = impl_->dropped_writes.load(std::memory_order_relaxed);
    s.direct_io_opens         = impl_->direct_opens.load(std::memory_order_relaxed);
    s.buffered_fallback_opens = impl_->buffered_opens.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(impl_->wmu);
        s.pending_write_bytes = impl_->pending_write_bytes;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    s.disk_bytes = impl_->disk_bytes;
    return s;
}

} // namespace armature::cache
