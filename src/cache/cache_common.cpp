// src/cache/cache_common.cpp — KVPoolGeometry, AlignedBuffer pool, and BLAKE3 public helpers.

#include "armature/cache.hpp"
#include "blake3.hpp"
#include "platform/direct_io.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace armature {

namespace {

bool add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    *out = a + b;
    return true;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

bool checked_align_up(uint64_t v, uint64_t a, uint64_t* out) noexcept {
    if (a == 0 || (a & (a - 1)) != 0) return false;
    const uint64_t mask = a - 1;
    if (v > std::numeric_limits<uint64_t>::max() - mask) return false;
    *out = (v + mask) & ~mask;
    return true;
}

constexpr bool is_wht_kv_dtype(KVDtype dt) noexcept {
    return dt == KVDtype::WHT_KQ8B16_VQ8B32 || dt == KVDtype::WHT_KQ8B16_VQ4B32;
}

bool kv_row_total_bytes(KVDtype dtype, uint64_t elems, uint64_t* out_bytes, bool* out_overflow) noexcept {
    *out_overflow = false;
    uint64_t t1 = 0, t2 = 0, t3 = 0, sum = 0;
    switch (dtype) {
        case KVDtype::BF16:
            if (!mul_u64(elems, 4ULL, out_bytes)) { *out_overflow = true; return false; }
            return true;
        case KVDtype::Q8_B32:
            if (!mul_u64(elems, 2ULL, &t1) || !mul_u64(elems / 32ULL, 4ULL, &t2) || !add_u64(t1, t2, out_bytes)) {
                *out_overflow = true;
                return false;
            }
            return true;
        case KVDtype::WHT_KQ8B16_VQ8B32:
            if (!mul_u64(elems / 16ULL, 2ULL, &t1) || !mul_u64(elems / 32ULL, 2ULL, &t2) ||
                !add_u64(elems, t1, &sum) || !add_u64(sum, elems, &sum) || !add_u64(sum, t2, out_bytes)) {
                *out_overflow = true;
                return false;
            }
            return true;
        case KVDtype::WHT_KQ8B16_VQ4B32:
            if (!mul_u64(elems / 16ULL, 2ULL, &t1) || !mul_u64(elems / 32ULL, 2ULL, &t2) ||
                !add_u64(elems, t1, &sum) || !add_u64(sum, elems / 2ULL, &sum) || !add_u64(sum, t2, out_bytes)) {
                *out_overflow = true;
                return false;
            }
            return true;
        case KVDtype::FP8_E4M3:
            // Single-plane compressed latent KV (e.g. MLA/CSA2): K data + FP16 block scales per 32 elems.
            if (!mul_u64(elems / 32ULL, 2ULL, &t1) || !add_u64(elems, t1, out_bytes)) {
                *out_overflow = true;
                return false;
            }
            return true;
        case KVDtype::FP4_E2M1_G16:
            // Single-plane FP4 E2M1 + E4M3 scale per 16 elems.
            if (!add_u64(elems / 2ULL, elems / 16ULL, out_bytes)) {
                *out_overflow = true;
                return false;
            }
            return true;
    }
    (void)t3;
    return false;
}

} // namespace

Status KVPoolGeometry::compute(const KVGeometrySpec& spec,
                               KVDtype kv_dtype,
                               uint32_t page_tokens,
                               KVPoolGeometry* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute: out is null");
    }
    if (spec.num_full_layers == 0 || spec.num_kv_heads == 0 || spec.head_dim == 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "KVPoolGeometry::compute: num_full_layers, num_kv_heads and head_dim must be > 0");
    }
    if (page_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute: page_tokens must be > 0");
    }
    const uint64_t elems = static_cast<uint64_t>(spec.num_kv_heads) * spec.head_dim;
    uint64_t row_bytes = 0;
    bool row_overflow = false;
    if (!kv_row_total_bytes(kv_dtype, elems, &row_bytes, &row_overflow)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           row_overflow ? "KVPoolGeometry::compute: row_bytes overflow"
                                        : "KVPoolGeometry::compute: unknown KVDtype");
    }
    if (kv_dtype != KVDtype::BF16 && (elems % 32ULL) != 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "KVPoolGeometry::compute: quantized KV needs num_kv_heads * head_dim % 32 == 0");
    }
    if (is_wht_kv_dtype(kv_dtype) && spec.head_dim != 128) {
        return Status::Err(ErrorCode::Unsupported,
                           "KVPoolGeometry::compute: WHT KV dtypes require head_dim == 128 (WHT-128)");
    }

    uint64_t index_tok_bytes = 0;
    if (spec.index_key_dim > 0) {
        if (spec.index_compress_ratio == 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "KVPoolGeometry::compute: index_key_dim > 0 requires index_compress_ratio > 0");
        }
        if ((page_tokens % spec.index_compress_ratio) != 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "KVPoolGeometry::compute: page_tokens must be a multiple of index_compress_ratio");
        }
        const uint64_t idx_row_bytes = static_cast<uint64_t>(spec.index_key_dim) * 2ULL; // BF16
        if ((idx_row_bytes % spec.index_compress_ratio) != 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "KVPoolGeometry::compute: index_key_dim * 2 must divide by index_compress_ratio");
        }
        index_tok_bytes = idx_row_bytes / spec.index_compress_ratio;
    } else if (spec.index_compress_ratio != 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "KVPoolGeometry::compute: index_compress_ratio set without index_key_dim");
    }

    uint64_t layer_tok       = 0;
    uint64_t tok_bytes       = 0;
    uint64_t page_bytes      = 0;
    uint64_t page_disk_bytes = 0;
    if (!add_u64(row_bytes, index_tok_bytes, &layer_tok) ||
        !mul_u64(layer_tok, spec.num_full_layers, &tok_bytes) ||
        !mul_u64(tok_bytes, page_tokens, &page_bytes) ||
        !checked_align_up(page_bytes, kSsdFileAlign, &page_disk_bytes)) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute: uint64_t overflow");
    }

    out->spec              = spec;
    out->kv_dtype          = kv_dtype;
    out->page_tokens       = page_tokens;
    out->layer_token_bytes = layer_tok;
    out->token_bytes       = tok_bytes;
    out->page_bytes        = page_bytes;
    out->page_disk_bytes   = page_disk_bytes;
    return Status::Ok();
}

namespace cache {

namespace {

struct PoolEntry {
    uint8_t* ptr      = nullptr;
    uint64_t capacity = 0;
};

struct BufferPool {
    std::mutex             mu;
    std::vector<PoolEntry> free_list;
    uint64_t               total_bytes = 0;

    ~BufferPool() {
        for (const auto& e : free_list) {
            platform::free_aligned(e.ptr);
        }
        free_list.clear();
        total_bytes = 0;
    }
};

BufferPool& buffer_pool() {
    static BufferPool pool;
    return pool;
}

} // namespace

uint64_t AlignedBuffer::bucket_capacity(uint64_t bytes) noexcept {
    if (bytes == 0) return 0;
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    uint64_t aligned = 0;
    if (!checked_align_up(bytes, kSsdFileAlign, &aligned)) return 0;
    if (aligned <= (8ULL * kMiB)) return aligned;
    if (aligned <= (64ULL * kMiB)) return 64ULL * kMiB;
    if (aligned <= (192ULL * kMiB)) return 192ULL * kMiB;
    uint64_t bucket = 0;
    if (!checked_align_up(aligned, 64ULL * kMiB, &bucket)) return 0;
    return bucket;
}

Status AlignedBuffer::allocate(uint64_t bytes, AlignedBuffer* out) noexcept {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "AlignedBuffer::allocate out is null");
    out->reset();
    if (bytes == 0) return Status::Ok();

    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    uint64_t aligned = 0;
    if (!checked_align_up(bytes, kSsdFileAlign, &aligned)) {
        return Status::Err(ErrorCode::OutOfMemory, "AlignedBuffer::allocate size overflow");
    }
    const uint64_t cap = bucket_capacity(bytes);
    if (cap == 0 || cap < aligned || cap > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return Status::Err(ErrorCode::OutOfMemory, "AlignedBuffer::allocate bucket capacity overflow");
    }

    if (aligned >= kPoolMinBytes) {
        BufferPool& pool = buffer_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        size_t   best_idx = SIZE_MAX;
        uint64_t best_sz  = UINT64_MAX;
        const uint64_t max_reuse =
            (cap <= std::numeric_limits<uint64_t>::max() - (64ULL * kMiB))
                ? (cap + (64ULL * kMiB))
                : std::numeric_limits<uint64_t>::max();
        // LIFO scan so recycled slabs stay hot in CPU TLB & L2/L3.
        for (size_t ri = pool.free_list.size(); ri > 0; --ri) {
            const size_t   i  = ri - 1u;
            const uint64_t sz = pool.free_list[i].capacity;
            if (sz >= aligned && sz <= max_reuse && sz < best_sz) {
                best_sz  = sz;
                best_idx = i;
                if (sz == cap || sz == aligned) break;
            }
        }
        if (best_idx == SIZE_MAX && aligned > (8ULL * kMiB)) {
            for (size_t ri = pool.free_list.size(); ri > 0; --ri) {
                const size_t   i  = ri - 1u;
                const uint64_t sz = pool.free_list[i].capacity;
                if (sz >= aligned && sz < best_sz) {
                    best_sz  = sz;
                    best_idx = i;
                }
            }
        }
        if (best_idx != SIZE_MAX) {
            uint8_t* reused = pool.free_list[best_idx].ptr;
            pool.total_bytes -= best_sz;
            pool.free_list[best_idx] = pool.free_list.back();
            pool.free_list.pop_back();
            if (aligned > bytes) {
                std::memset(reused + bytes, 0, static_cast<size_t>(aligned - bytes));
            }
            out->ptr = reused;
            out->size = aligned;
            out->capacity = best_sz;
            return Status::Ok();
        }
    }

    void* mem = platform::alloc_aligned(kSsdFileAlign, static_cast<size_t>(cap));
    if (!mem) {
        return Status::Err(ErrorCode::OutOfMemory, "AlignedBuffer allocation failed");
    }
    if (aligned > bytes) {
        std::memset(static_cast<uint8_t*>(mem) + bytes, 0, static_cast<size_t>(aligned - bytes));
    }
    out->ptr = static_cast<uint8_t*>(mem);
    out->size = aligned;
    out->capacity = cap;
    return Status::Ok();
}

void AlignedBuffer::reset() noexcept {
    if (!ptr) {
        size = 0;
        capacity = 0;
        return;
    }
    const uint64_t cap = (capacity >= size) ? capacity : size;
    if (cap >= kPoolMinBytes) {
        BufferPool& pool = buffer_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.free_list.size() < kPoolMaxEntries &&
            pool.total_bytes <= kPoolMaxTotal &&
            cap <= kPoolMaxTotal - pool.total_bytes) {
            pool.free_list.push_back({ptr, cap});
            pool.total_bytes += cap;
            ptr = nullptr;
            size = 0;
            capacity = 0;
            return;
        }
    }
    platform::free_aligned(ptr);
    ptr = nullptr;
    size = 0;
    capacity = 0;
}

void AlignedBuffer::prewarm(uint64_t bytes, uint32_t count) noexcept {
    if (bytes == 0 || count == 0) return;
    std::vector<AlignedBuffer> bufs(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (allocate(bytes, &bufs[i]).ok() && bufs[i].ptr != nullptr) {
            auto* vp = reinterpret_cast<volatile uint8_t*>(bufs[i].ptr);
            for (uint64_t off = 0; off < bufs[i].capacity; off += kSsdFileAlign) {
                vp[off] = static_cast<uint8_t>(1u);
            }
        }
    }
}

size_t AlignedBuffer::pooled_entry_count() noexcept {
    BufferPool& pool = buffer_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    return pool.free_list.size();
}

Hash256 blake3_hash(const void* data, size_t len) noexcept {
    return detail::blake3_hash(data, len);
}

Hash256 hash_prefix_page(const Hash256& parent_hash,
                         const int32_t* page_tokens,
                         uint32_t count) noexcept {
    detail::Blake3Hasher h;
    h.update("ARM_PAGE_V1", 11);
    h.update(parent_hash.data(), parent_hash.size());
    h.update(&count, sizeof(count));
    if (page_tokens && count > 0) {
        h.update(page_tokens, static_cast<size_t>(count) * sizeof(int32_t));
    }
    return h.finalize();
}

Hash256 hash_leaf_entry(const Hash256& build_fp,
                        const int32_t* prompt_tokens,
                        uint32_t prompt_len) noexcept {
    detail::Blake3Hasher h;
    h.update("ARM_LEAF_V1", 11);
    h.update(build_fp.data(), build_fp.size());
    h.update(&prompt_len, sizeof(prompt_len));
    if (prompt_tokens && prompt_len > 0) {
        h.update(prompt_tokens, static_cast<size_t>(prompt_len) * sizeof(int32_t));
    }
    return h.finalize();
}

std::string hash_to_hex(const Hash256& h) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2]     = kHex[h[i] >> 4];
        out[i * 2 + 1] = kHex[h[i] & 0x0Fu];
    }
    return out;
}

} // namespace cache
} // namespace armature
