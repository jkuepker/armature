#pragma once

// include/armature/cache.hpp — Logical KV geometry, aligned CPU buffers, BLAKE3,
// RadixTree, continuous-batching Scheduler, and cross-platform direct-I/O SsdStore.
// Zero physical GPU memory or vendor-specific types.

#include "armature/engine.hpp"
#include "armature/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace armature {

inline constexpr uint32_t kDefaultGlobalPageTokens = 256;
inline constexpr uint32_t kRingMargin              = 16;
inline constexpr uint64_t kSsdFileAlign            = 16384; // 16 KiB super-alignment (O_DIRECT + F_NOCACHE safe)
inline constexpr uint32_t kSsdFormatVersionV2      = 2;
inline constexpr uint32_t kMaxSnapshotSections     = 16;

inline constexpr char kSsdGlobalPageMagic[4] = {'I', 'D', 'K', 'P'};
inline constexpr char kSsdLeafTailMagic[4]   = {'I', 'D', 'K', 'T'};

constexpr uint32_t snapshot_tag(char a, char b, char c, char d) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(a))
         | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

struct KVGeometrySpec {
    uint32_t num_full_layers      = 0;
    uint32_t num_kv_heads         = 0;
    uint32_t head_dim             = 0;
    uint32_t sink_anchor_tokens   = 0;
    uint32_t hot_tail_tokens      = 0;
    uint32_t index_key_dim        = 0;
    uint32_t index_compress_ratio = 0;
};

struct KVPoolGeometry {
    KVGeometrySpec spec{};
    KVDtype        kv_dtype          = KVDtype::BF16;
    uint32_t       page_tokens       = kDefaultGlobalPageTokens;
    uint64_t       layer_token_bytes = 0;
    uint64_t       token_bytes       = 0;
    uint64_t       page_bytes        = 0;
    uint64_t       page_disk_bytes   = 0;

    static Status compute(const KVGeometrySpec& spec,
                          KVDtype kv_dtype,
                          uint32_t page_tokens,
                          KVPoolGeometry* out);

    uint64_t ram_bytes_for(uint32_t max_model_len) const noexcept {
        return ((uint64_t(max_model_len) + page_tokens - 1) / page_tokens) * page_bytes;
    }
};

struct SnapshotSectionDesc {
    uint32_t tag;
    uint32_t flags;
    uint64_t offset;
    uint64_t bytes;
};
static_assert(sizeof(SnapshotSectionDesc) == 24, "SnapshotSectionDesc frozen at 24 B");

#pragma pack(push, 1)

struct SsdGlobalPageHeader {
    char     magic[4];
    uint32_t format_version;
    uint32_t page_tokens;
    uint8_t  kv_dtype;
    uint8_t  num_full_layers;
    uint16_t model_family;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint64_t payload_bytes;
    uint8_t  build_fp[32];
    uint8_t  prefix_hash[32];
    uint8_t  padding[16384 - 96];
};
static_assert(sizeof(SsdGlobalPageHeader) == 16384, "SsdGlobalPageHeader frozen at 16 KiB");

struct SsdLeafTailHeaderV2 {
    char                magic[4];
    uint32_t            format_version;
    uint32_t            prompt_len;
    uint16_t            model_family;
    uint16_t            layout_version;
    uint32_t            num_sections;
    uint32_t            reserved_u32;
    uint64_t            payload_bytes;
    uint8_t             build_fp[32];
    uint8_t             entry_hash[32];
    SnapshotSectionDesc sections[kMaxSnapshotSections];
    uint8_t             padding[16384 - 480];
};
static_assert(sizeof(SsdLeafTailHeaderV2) == 16384, "SsdLeafTailHeaderV2 frozen at 16 KiB");

#pragma pack(pop)

namespace cache {

struct AlignedBuffer {
    uint8_t* ptr      = nullptr;
    uint64_t size     = 0;
    uint64_t capacity = 0;

    static constexpr uint64_t kPoolMinBytes   = 1ULL * 1024 * 1024;
    static constexpr uint64_t kPoolMaxTotal   = 3072ULL * 1024 * 1024;
    static constexpr size_t   kPoolMaxEntries = 128;

    AlignedBuffer() noexcept = default;
    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr(other.ptr), size(other.size), capacity(other.capacity) {
        other.ptr = nullptr;
        other.size = 0;
        other.capacity = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = other.ptr;
            size = other.size;
            capacity = other.capacity;
            other.ptr = nullptr;
            other.size = 0;
            other.capacity = 0;
        }
        return *this;
    }

    static Status   allocate(uint64_t bytes, AlignedBuffer* out) noexcept;
    static uint64_t bucket_capacity(uint64_t bytes) noexcept;
    static void     prewarm(uint64_t bytes, uint32_t count) noexcept;
    static size_t   pooled_entry_count() noexcept;

    void reset() noexcept;
    bool valid() const noexcept { return ptr != nullptr && size > 0; }
};

struct RecurrentStateSnapshot {
    Hash256       entry_hash{};
    Hash256       build_fp{};
    uint32_t      prompt_len     = 0;
    std::string   model_family;
    uint16_t      layout_version = 0;
    uint32_t      num_sections   = 0;
    std::array<SnapshotSectionDesc, kMaxSnapshotSections> sections{};
    AlignedBuffer payload;

    uint64_t payload_bytes() const noexcept { return payload.size; }
};

// Pure-CPU BLAKE3 helpers (no external crypto dependency).
Hash256 blake3_hash(const void* data, size_t len) noexcept;
Hash256 hash_prefix_page(const Hash256& parent_hash,
                         const int32_t* page_tokens,
                         uint32_t count) noexcept;
Hash256 hash_leaf_entry(const Hash256& build_fp,
                        const int32_t* prompt_tokens,
                        uint32_t prompt_len) noexcept;
std::string hash_to_hex(const Hash256& h);

// Logical prefix-tree storing page IDs and optional leaf hashes (pure CPU, thread-safe).
class RadixTree {
public:
    struct LookupResult {
        uint32_t             matched_pages = 0;
        std::vector<int32_t> page_ids;
        std::vector<Hash256> page_hashes;
        Hash256              last_page_hash{};
    };

    explicit RadixTree(uint32_t page_tokens = kDefaultGlobalPageTokens);
    ~RadixTree();

    RadixTree(const RadixTree&) = delete;
    RadixTree& operator=(const RadixTree&) = delete;

    LookupResult match_prefix(const int32_t* tokens, size_t count) const;

    void insert_pages(const int32_t* tokens,
                      size_t count,
                      const std::vector<int32_t>& page_ids);

    // Evicts oldest unreferenced leaf page (refcount == 0); returns page_id or -1 if none.
    int32_t evict_lru_page();

    void pin_pages(const std::vector<int32_t>& page_ids);
    void unpin_pages(const std::vector<int32_t>& page_ids);

    size_t node_count() const noexcept;
    void   clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Continuous-batching logical request scheduler (decode-priority + chunked prefill).
struct SchedulerConfig {
    uint32_t max_num_seqs     = 16;
    uint32_t prefill_chunk    = 4096;
    uint32_t busy_chunk       = 2048;
    uint32_t max_model_len    = 65536;
};

struct ScheduledRequest {
    uint64_t request_id    = 0;
    uint32_t slot_id       = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t computed_pos  = 0;
    uint32_t max_tokens    = 0;
    uint32_t decoded_count = 0;
    bool     is_prefilling = true;
};

struct StepPlan {
    std::vector<uint32_t> decode_slots;
    int32_t               prefill_slot   = -1;
    uint32_t              prefill_start  = 0;
    uint32_t              prefill_tokens = 0;
};

class Scheduler {
public:
    explicit Scheduler(SchedulerConfig cfg = {});
    ~Scheduler();

    Status admit(uint64_t request_id,
                 uint32_t prompt_tokens,
                 uint32_t cached_tokens,
                 uint32_t max_tokens,
                 uint32_t* out_slot_id);

    StepPlan next_step() const;
    void     advance_prefill(uint32_t slot_id, uint32_t tokens_done);
    void     advance_decode(uint32_t slot_id, uint32_t tokens_emitted);
    void     finish(uint32_t slot_id);

    uint32_t running_count() const noexcept;
    uint32_t waiting_count() const noexcept;
    bool     slot_active(uint32_t slot_id) const noexcept;
    std::vector<ScheduledRequest> active_requests() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct SsdStoreIdentity {
    std::string model_family;
    uint16_t    layout_version = 1;
};

struct SsdStoreStats {
    uint64_t hits        = 0;
    uint64_t misses      = 0;
    uint64_t read_bytes  = 0;
    uint64_t write_bytes = 0;
    double   read_secs   = 0.0;
    uint64_t disk_bytes  = 0;
};

// Cross-platform 16 KiB-aligned direct-I/O NVMe prefix cache (`F_NOCACHE` macOS / `O_DIRECT` Linux).
class SsdStore {
public:
    SsdStore();
    ~SsdStore();

    SsdStore(const SsdStore&) = delete;
    SsdStore& operator=(const SsdStore&) = delete;

    Status open(const std::string& dir,
                uint64_t max_bytes,
                const Hash256& build_fp,
                const KVPoolGeometry& geom,
                const SsdStoreIdentity& identity,
                uint32_t io_threads = 4);

    void close();
    bool is_open() const noexcept;

    bool   has_page(const Hash256& prefix_hash) const;
    Status write_page(const Hash256& prefix_hash, const void* aligned_payload, uint64_t bytes);
    Status read_page(const Hash256& prefix_hash, void* aligned_dst, uint64_t bytes);

    bool   has_leaf_snapshot(const Hash256& entry_hash) const;
    Status write_leaf_snapshot(const RecurrentStateSnapshot& snap);
    Status read_leaf_snapshot(const Hash256& entry_hash, RecurrentStateSnapshot* out);

    SsdStoreStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<SuffixAutomaton> create_suffix_automaton(uint32_t min_ngram,
                                                         uint32_t confident_match,
                                                         uint32_t max_copy_k,
                                                         uint32_t cooldown_steps,
                                                         std::vector<int32_t> stop_token_ids);

} // namespace cache
} // namespace armature
