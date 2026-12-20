// src/cache/cache_common.cpp — KVPoolGeometry, AlignedBuffer pool, and BLAKE3 public helpers.

#include "armature/cache.hpp"
#include "blake3.hpp"
#include "platform/direct_io.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace armature {

namespace {

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

uint64_t bytes_per_kv_token_per_layer(const KVGeometrySpec& spec, KVDtype dtype) noexcept {
    const uint64_t elems_kv = 2ULL * spec.num_kv_heads * spec.head_dim;
    switch (dtype) {
        case KVDtype::BF16:
            return elems_kv * 2ULL;
        case KVDtype::FP8_E4M3:
            return elems_kv;
        case KVDtype::Q8_B32: {
            const uint64_t blocks = (elems_kv + 31ULL) / 32ULL;
            return elems_kv + blocks * 2ULL;
        }
        case KVDtype::WHT_KQ8B16_VQ8B32: {
            const uint64_t k_elems = uint64_t(spec.num_kv_heads) * spec.head_dim;
            const uint64_t v_elems = k_elems;
            return k_elems + ((k_elems + 15ULL) / 16ULL) * 2ULL
                 + v_elems + ((v_elems + 31ULL) / 32ULL) * 2ULL;
        }
        case KVDtype::WHT_KQ8B16_VQ4B32: {
            const uint64_t k_elems = uint64_t(spec.num_kv_heads) * spec.head_dim;
            const uint64_t v_elems = k_elems;
            return k_elems + ((k_elems + 15ULL) / 16ULL) * 2ULL
                 + (v_elems + 1ULL) / 2ULL + ((v_elems + 31ULL) / 32ULL) * 2ULL;
        }
        case KVDtype::FP4_E2M1_G16: {
            const uint64_t blocks = (elems_kv + 15ULL) / 16ULL;
            return (elems_kv + 1ULL) / 2ULL + blocks;
        }
    }
    return 0;
}

} // namespace

Status KVPoolGeometry::compute(const KVGeometrySpec& spec,
                               KVDtype kv_dtype,
                               uint32_t page_tokens,
                               KVPoolGeometry* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute out is null");
    }
    if (spec.num_full_layers == 0 || spec.num_kv_heads == 0 || spec.head_dim == 0 || page_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute requires non-zero geometry");
    }
    uint64_t layer_tok = bytes_per_kv_token_per_layer(spec, kv_dtype);
    if (spec.index_key_dim > 0 && spec.index_compress_ratio > 0) {
        // Optional sparse indexer key storage per layer per token (BF16).
        layer_tok += (uint64_t(spec.index_key_dim) * 2ULL + spec.index_compress_ratio - 1)
                   / spec.index_compress_ratio;
    }
    const uint64_t tok_bytes  = layer_tok * spec.num_full_layers;
    const uint64_t page_bytes = tok_bytes * page_tokens;

    out->spec              = spec;
    out->kv_dtype          = kv_dtype;
    out->page_tokens       = page_tokens;
    out->layer_token_bytes = layer_tok;
    out->token_bytes       = tok_bytes;
    out->page_bytes        = page_bytes;
    out->page_disk_bytes   = align_up(page_bytes, kSsdFileAlign);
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
    const uint64_t aligned = align_up(bytes, kSsdFileAlign);
    if (aligned < kPoolMinBytes) return aligned;
    uint64_t cap = kPoolMinBytes;
    while (cap < aligned && cap < (1ULL << 62)) {
        cap <<= 1;
    }
    return cap;
}

Status AlignedBuffer::allocate(uint64_t bytes, AlignedBuffer* out) noexcept {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "AlignedBuffer::allocate out is null");
    out->reset();
    if (bytes == 0) return Status::Ok();

    const uint64_t aligned = align_up(bytes, kSsdFileAlign);
    const uint64_t cap = bucket_capacity(aligned);

    if (cap >= kPoolMinBytes) {
        BufferPool& pool = buffer_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        for (size_t i = 0; i < pool.free_list.size(); ++i) {
            if (pool.free_list[i].capacity == cap) {
                out->ptr = pool.free_list[i].ptr;
                out->size = aligned;
                out->capacity = cap;
                pool.total_bytes -= cap;
                pool.free_list[i] = pool.free_list.back();
                pool.free_list.pop_back();
                return Status::Ok();
            }
        }
    }

    void* mem = platform::alloc_aligned(kSsdFileAlign, static_cast<size_t>(cap));
    if (!mem) {
        return Status::Err(ErrorCode::OutOfMemory, "AlignedBuffer allocation failed");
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
    if (capacity >= kPoolMinBytes) {
        BufferPool& pool = buffer_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        if (pool.free_list.size() < kPoolMaxEntries && pool.total_bytes + capacity <= kPoolMaxTotal) {
            pool.free_list.push_back({ptr, capacity});
            pool.total_bytes += capacity;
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
    std::vector<AlignedBuffer> bufs;
    bufs.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        AlignedBuffer b;
        if (!allocate(bytes, &b).ok()) break;
        bufs.push_back(std::move(b));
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
