#pragma once

// include/armature/cache.hpp — Logical KV geometry, aligned CPU buffers, BLAKE3,
// RadixTree, continuous-batching Scheduler, and cross-platform direct-I/O SsdStore.
// Zero physical GPU memory or vendor-specific types.

#include "armature/engine.hpp"
#include "armature/types.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <utility>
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

// Optional extensible ring/recurrent metadata persisted in the `.idt` tail header (reserved padding, so
// legacy files and legacy writers read/write all-zero defaults). Families map their per-region byte counts
// (e.g. swa/conv/draft/hot-bf16) onto `RecurrentStateSnapshot::sections`.
struct RingSnapshotMeta {
    uint32_t swa_rows        = 0; // unrolled sliding-window rows captured
    uint32_t draft_ctx_rows  = 0; // draft-context rows captured
    uint8_t  kv_dtype        = 0; // raw `KVDtype` value of the captured rows
    uint8_t  has_draft_state = 0; // family-defined bitmask (e.g. bit0 / bit1 = draft-state kinds)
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
    RingSnapshotMeta ring{}; // appended last: existing aggregate initializers stay valid

    uint64_t payload_bytes() const noexcept { return payload.size; }
};

// Payload checksum flavor persisted per file. `Full` (default) hashes every byte. `Strided16K` hashes
// `len` plus the first 256 B of every 16 KiB page (payloads <= 16 KiB hash fully), making verification of
// multi-100 MB snapshots nearly free. Readers ALWAYS verify with the mode stored on disk.
enum class SsdChecksumMode : uint8_t {
    Full       = 0,
    Strided16K = 1,
};

Hash256 ssd_payload_checksum(const void* data, uint64_t len, SsdChecksumMode mode) noexcept;

// Pure-CPU BLAKE3 helpers (no external crypto dependency).
Hash256 blake3_hash(const void* data, size_t len) noexcept;
Hash256 hash_prefix_page(const Hash256& parent_hash,
                         const int32_t* page_tokens,
                         uint32_t count) noexcept;
Hash256 hash_leaf_entry(const Hash256& build_fp,
                        const int32_t* prompt_tokens,
                        uint32_t prompt_len) noexcept;
std::string hash_to_hex(const Hash256& h);

// Bitwise-safe resume cursor: aligns `candidate_resume` so the remaining non-cached tail is at least
// `min_pass_rows` rows (backing off by at most `max_backoff` from `snapshot_len` when a snapshot is
// used). Returns 0 when no safe resume position exists.
constexpr uint32_t align_resume_len_bitwise(uint32_t prompt_len,
                                            uint32_t candidate_resume,
                                            uint32_t snapshot_len,
                                            uint32_t max_backoff,
                                            uint32_t min_pass_rows) noexcept {
    if (candidate_resume == 0 || prompt_len == 0 || prompt_len <= min_pass_rows) return 0;
    uint32_t resume = candidate_resume;
    if (resume >= prompt_len) resume = prompt_len - 1;
    const uint32_t rem = prompt_len - resume;
    if (rem < min_pass_rows) {
        const uint32_t needed_backoff = min_pass_rows - rem;
        if (resume <= needed_backoff) return 0;
        resume -= needed_backoff;
    }
    if (snapshot_len > 0) {
        if (resume > snapshot_len || (snapshot_len - resume) > max_backoff) return 0;
    }
    return resume;
}

// Family-supplied resume parameters for `RadixPrefixTree::lookup` (the tree knows no family constants).
struct ResumePolicy {
    uint32_t granularity   = 1; // absolute resume grid (1 = any position)
    uint32_t max_backoff   = 0;
    uint32_t min_pass_rows = 0;
    // Optional snapshot-boundary oracle: a snapshot candidate is probed just past every token for which
    // this returns true (e.g. end-of-turn / message delimiters). Null => no boundary probing.
    std::function<bool(int32_t)> is_boundary;

    uint32_t floor_to_grid(uint32_t n) const noexcept {
        return (granularity <= 1u) ? n : (n / granularity) * granularity;
    }
    bool boundary(int32_t tok) const { return is_boundary && is_boundary(tok); }
};

// Grid-floored candidate snapshot lengths just past every boundary token in `token_ids[0..num_tokens)`.
std::vector<uint32_t> find_snapshot_boundaries(const int32_t* token_ids,
                                               uint32_t num_tokens,
                                               const ResumePolicy& policy);

// Process-local atomic counters coordinating burst coalescing between HTTP handlers / batch submitters
// and an engine worker loop (0 on solo requests => zero added latency).
std::atomic<uint32_t>& global_inflight_burst_submits() noexcept;
std::atomic<uint32_t>& global_inflight_tokenizing() noexcept;
std::atomic<uint64_t>& global_burst_coalesce_waits() noexcept;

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

class SsdStore;

// -----------------------------------------------------------------------------------------------------
// Production two-tier (RAM / SSD) content-addressed prefix tree.
//
// Pages are keyed by a BLAKE3 chain seeded with `build_fp`, so a different build never aliases. Leaf
// ("prompt-boundary") snapshots are opaque `shared_ptr<void>` payloads owned by the engine; the tree only
// tracks their RAM byte charge for LRU budget eviction. No physical pool is ever touched here: physical page
// ids are plain integers handed in/out by the GPU engine.
// -----------------------------------------------------------------------------------------------------
struct RadixLookupResult {
    uint32_t             matched_full_pages = 0; // pages matched from the start
    uint32_t             raw_matched_tokens = 0; // raw matched token length before alignment
    uint32_t             effective_resume   = 0; // resume cursor AFTER bitwise-safe alignment
    uint32_t             snapshot_len       = 0; // matched leaf snapshot prompt_len (0 if none)
    bool                 all_pages_in_ram   = false;
    bool                 any_from_ram       = false;
    bool                 any_from_ssd       = false;
    bool                 has_leaf_snapshot  = false;
    bool                 leaf_in_ram        = false;
    bool                 leaf_on_ssd        = false;
    Hash256              leaf_entry_hash{};
    std::vector<Hash256> page_hashes;  // chained hashes [0 .. matched_full_pages)
    std::vector<int32_t> ram_page_ids; // physical page id, -1 => must be loaded from SSD
};

class RadixPrefixTree {
public:
    RadixPrefixTree(const Hash256& build_fp, uint32_t page_tokens, uint64_t max_ram_snapshot_bytes);
    ~RadixPrefixTree();

    RadixPrefixTree(const RadixPrefixTree&) = delete;
    RadixPrefixTree& operator=(const RadixPrefixTree&) = delete;

    // Insert/refresh `num_pages` full pages of `token_ids[0 .. num_pages * page_tokens)`.
    // `physical_page_ids` may be null (page not resident in RAM). Existing nodes keep their
    // placement unless a non-negative id is supplied / `on_ssd` is set.
    void insert_pages(const int32_t* token_ids,
                      uint32_t num_pages,
                      const int32_t* physical_page_ids,
                      bool on_ssd,
                      std::vector<Hash256>* out_page_hashes = nullptr);

    // Register a prompt-boundary snapshot. `ram_snap` may be null (SSD-only); `ram_bytes` is its RAM charge.
    // Re-inserting the same prefix replaces the previous RAM payload.
    void insert_leaf_snapshot(const int32_t* token_ids,
                              uint32_t prompt_len,
                              std::shared_ptr<void> ram_snap,
                              uint64_t ram_bytes,
                              bool on_ssd);

    // Pre-evict LRU RAM snapshots so `incoming_bytes` fits the budget (call BEFORE allocating).
    void evict_ram_snapshots_for_incoming(uint64_t incoming_bytes);

    std::shared_ptr<void> get_ram_leaf_snapshot(const Hash256& entry_hash);
    template <typename T>
    std::shared_ptr<T> get_ram_leaf_snapshot_as(const Hash256& entry_hash) {
        return std::static_pointer_cast<T>(get_ram_leaf_snapshot(entry_hash));
    }

    void mark_page_evicted_from_ram(const Hash256& page_hash);
    void mark_page_in_ram(const Hash256& page_hash, int32_t physical_page_id);
    void mark_page_on_ssd(const Hash256& page_hash);
    void mark_leaf_on_ssd(const Hash256& entry_hash);

    void add_page_ref(const Hash256& page_hash);
    void release_page_ref(const Hash256& page_hash);

    // Lowest-LRU unreferenced RAM-resident page. Does not mutate the tree.
    bool select_evictable_ram_page(Hash256* out_page_hash, int32_t* out_physical_page_id) const;

    // Longest usable prefix across RAM and (optionally) SSD. Snapshot candidates (registered leaves, SSD
    // tails, the grid-floored prompt, policy boundaries) are floored to `policy.granularity`.
    // When `require_snapshot == false`, falls back to page-only matches.
    RadixLookupResult lookup(const int32_t* token_ids,
                             uint32_t num_tokens,
                             const SsdStore* ssd,
                             bool require_snapshot,
                             const ResumePolicy& policy) const;

    uint64_t ram_snapshot_bytes_used() const noexcept;
    uint32_t cached_ram_pages_count() const noexcept;
    size_t   page_node_count() const noexcept;
    size_t   leaf_count() const noexcept;
    uint64_t hits_total() const noexcept;
    uint64_t queries_total() const noexcept;
    void     clear();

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

// -----------------------------------------------------------------------------------------------------
// Production continuous-batching scheduler (request lifecycle, chunked prefill, decode streaming).
//
// GPU-free: all KV state is addressed by logical `seq_id` through the `SchedulerKVBackend` interface that
// each GPU engine implements over its own physical pools. Family/arch knobs arrive via `SchedulerHooks`.
// -----------------------------------------------------------------------------------------------------
enum class SeqPhase : uint8_t {
    Idle       = 0,
    Waiting    = 1,
    Prefilling = 2,
    Decoding   = 3,
    Finished   = 4,
};

struct SchedulerPrefixMatch {
    uint32_t matched_tokens  = 0;
    bool     has_draft_state = false; // restored speculative-draft state (opaque to the scheduler)
    double   ssd_load_ms     = 0.0;
    uint64_t ssd_read_bytes  = 0;
};

class SchedulerKVBackend {
public:
    virtual ~SchedulerKVBackend() = default;

    virtual Status acquire_slot(uint32_t seq_id) = 0;
    virtual void   release_slot(uint32_t seq_id) = 0;

    // Look up + restore the longest cached prefix for `seq_id`. Errors / zero matches are treated as a miss.
    virtual Status lookup_and_restore(uint32_t seq_id,
                                      const int32_t* token_ids,
                                      uint32_t num_tokens,
                                      SchedulerPrefixMatch* out) = 0;

    virtual Status ensure_capacity(uint32_t seq_id, uint32_t target_len) = 0;

    // Scheduler-owned logical sequence length (KV rows committed); backends may mirror it.
    virtual void set_seq_len(uint32_t seq_id, uint32_t len) { (void)seq_id; (void)len; }

    // Capture the prompt-boundary snapshot of `seq_id` (`draft_state_valid` = speculative-draft state is current).
    virtual Status capture_prompt_snapshot(uint32_t seq_id,
                                           const int32_t* token_ids,
                                           uint32_t prompt_len,
                                           bool draft_state_valid) {
        (void)seq_id; (void)token_ids; (void)prompt_len; (void)draft_state_valid;
        return Status::Ok();
    }

    virtual uint32_t pages_used() const noexcept { return 0; }
    virtual uint32_t pages_total() const noexcept { return 0; }
    virtual uint64_t ssd_hits_total() const noexcept { return 0; }
    virtual uint64_t ssd_read_bytes_total() const noexcept { return 0; }
    virtual double   ssd_read_seconds_total() const noexcept { return 0.0; }
};

struct SchedulerHooks {
    std::vector<int32_t> eos_token_ids;               // finish with Stop (unless ignore_eos / < min_tokens)
    uint32_t             min_pass_rows      = 0;      // never leave a non-final prefill remainder in [1, min_pass_rows)
    uint32_t             resume_granularity = 1;      // non-final prefill chunks end on this absolute grid
    uint32_t             max_chunk_rows     = 0;      // 0 => EngineConfig::prefill_chunk
    bool                 pack_whole_prompts = false;  // never splinter a prompt just to top off a busy step budget
    bool                 balanced_chunks    = false;  // evenly split multi-chunk prefills (no tiny tail cliff)
    bool                 defer_prompt_snapshot = false; // capture after the first decode steps instead of at prefill end
    uint32_t             ring_margin        = kRingMargin; // rows of ring slack preserved for deferred snapshots
    uint32_t             next_verify_rows   = 1;      // max rows a decode/verify step may write (spec width)
    uint32_t             deferred_min_steps = 3;      // decode steps before a deferred snapshot triggers
    uint32_t             deferred_min_ring_offset = 8;

    // Simple profile: FCFS chunked prefill, snapshot captured at prefill end.
    static SchedulerHooks simple(std::vector<int32_t> eos_ids, uint32_t min_rows = 0, uint32_t granularity = 1) {
        SchedulerHooks h;
        h.eos_token_ids      = std::move(eos_ids);
        h.min_pass_rows      = min_rows;
        h.resume_granularity = granularity > 0 ? granularity : 1u;
        return h;
    }
    // Packed profile: whole-prompt packing + anti-starvation aging + balanced chunks + deferred snapshot.
    static SchedulerHooks packed_deferred(std::vector<int32_t> eos_ids, uint32_t min_rows = 0, uint32_t granularity = 1) {
        SchedulerHooks h = simple(std::move(eos_ids), min_rows, granularity);
        h.pack_whole_prompts    = true;
        h.balanced_chunks       = true;
        h.defer_prompt_snapshot = true;
        return h;
    }
};

struct PrefillTask {
    uint32_t       slot_id        = 0;
    uint32_t       seq_id         = 0;
    uint64_t       request_id     = 0;
    const int32_t* token_ids      = nullptr; // full prompt (valid until the slot is released)
    uint32_t       prompt_len     = 0;
    uint32_t       chunk_start    = 0;
    uint32_t       chunk_tokens   = 0;
    bool           is_final_chunk = false;
    bool           has_restored_draft_state = false;
};

struct DecodeTask {
    uint32_t       slot_id    = 0;
    uint32_t       seq_id     = 0;
    uint64_t       request_id = 0;
    int32_t        last_token = 0;
    uint32_t       pos0       = 0;
    SamplingParams sampling{};
};

struct SchedulerStepPlan {
    std::vector<PrefillTask> prefill_tasks;
    std::vector<DecodeTask>  decode_tasks;
    bool empty() const noexcept { return prefill_tasks.empty() && decode_tasks.empty(); }
};

class ContinuousBatchScheduler {
public:
    // Anti-starvation: a prompt skipped this many times by whole-prompt packing is scheduled first next pass.
    static constexpr uint32_t kMaxPrefillSkips = 2u;

    ContinuousBatchScheduler(const EngineConfig& cfg, SchedulerKVBackend& kv, SchedulerHooks hooks = {});
    ~ContinuousBatchScheduler();

    ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
    ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;

    void     set_eos_token_ids(std::vector<int32_t> ids);
    void     set_max_chunk_rows(uint32_t max_chunk_rows) noexcept;
    uint32_t max_chunk_rows() const noexcept;

    Status enqueue(GenerationRequest req, TokenCallback on_event);

    // Honor cancellations, admit waiting requests (prefix lookup/restore), build the next step plan.
    // Callbacks are invoked AFTER the internal lock is released.
    Status schedule_next_step(SchedulerStepPlan* out_plan);

    Status complete_prefill_chunk(uint32_t slot_id,
                                  uint32_t chunk_tokens,
                                  int32_t first_sampled_token = -1,
                                  bool draft_state_valid = true);

    Status commit_decode_tokens(uint32_t slot_id,
                                const int32_t* accepted_tokens,
                                uint32_t num_tokens,
                                uint32_t spec_proposed = 0,
                                uint32_t spec_accepted = 0,
                                bool from_suffix_automaton = false,
                                uint32_t ring_rows_written = 0);

    void record_gpu_step_time(double step_seconds) noexcept;

    PrometheusSnapshot      metrics_snapshot() const;
    std::vector<SlotStatus> slots_status() const;

    uint32_t num_running() const noexcept;
    uint32_t num_waiting() const noexcept;
    bool     has_work() const noexcept;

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
    // Extended telemetry (production superset).
    uint64_t writes_total            = 0;
    uint64_t evictions_total         = 0;
    uint64_t dropped_writes_total    = 0;
    uint64_t pending_write_bytes     = 0;
    uint64_t direct_io_opens         = 0;
    uint64_t buffered_fallback_opens = 0;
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

    // Zero-copy variant: reads the payload straight into a caller-owned, 16 KiB-aligned `aligned_dst`
    // (`dst_capacity` >= payload bytes, checked AFTER header validation; otherwise InvalidArgument).
    // `out_meta` receives every field except `payload` (left untouched); `out_payload_bytes` the payload size.
    // On checksum failure the destination contents are unspecified.
    Status read_leaf_snapshot_into(const Hash256& entry_hash,
                                   void* aligned_dst,
                                   uint64_t dst_capacity,
                                   RecurrentStateSnapshot* out_meta,
                                   uint64_t* out_payload_bytes = nullptr);

    // Checksum flavor used by SUBSEQUENT writes (default Full). Existing files keep the mode they were
    // written with and are verified accordingly.
    void            set_checksum_mode(SsdChecksumMode mode) noexcept;
    SsdChecksumMode checksum_mode() const noexcept;

    // Parallel batch load of equally-sized pages (`bytes_each` 16 KiB-aligned, one dst per hash) across
    // up to `io_threads` threads. On any failure the first error is returned (other pages may be filled).
    Status read_pages_batch(const std::vector<Hash256>& prefix_hashes,
                            const std::vector<void*>& aligned_dsts,
                            uint64_t bytes_each,
                            uint64_t* out_total_bytes_read = nullptr,
                            double* out_elapsed_ms = nullptr);

    // `prompt_len` of every valid persisted leaf tail (`.idt`), indexed at open() from validated headers
    // only (corrupt / foreign-build / foreign-family tails are skipped). Sorted, unique.
    std::vector<uint32_t> tail_prompt_lengths() const;

    // Force the plain buffered path (no O_DIRECT / F_NOCACHE) for subsequent opens — for tests.
    void set_force_buffered_io(bool force) noexcept;

    // Bounded asynchronous writeback. `try_claim_async_write` de-duplicates concurrent writers of the same key.
    static constexpr uint64_t kDefaultMaxPendingWriteBytes = 2ULL * 1024 * 1024 * 1024;
    bool     try_claim_async_write(const Hash256& key);
    void     release_async_write_claim(const Hash256& key);
    // Returns false (and bumps dropped_writes_total) when `payload_bytes` would exceed the pending cap.
    bool     try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job);
    void     set_max_pending_write_bytes(uint64_t max_bytes) noexcept;
    uint64_t max_pending_write_bytes() const noexcept;
    uint64_t pending_write_bytes() const noexcept;
    uint64_t dropped_writes_total() const noexcept;
    // Run `job` on the read worker pool ahead of any queued reads.
    void     enqueue_priority_read(std::function<void()> job);
    // Block until all queued async writes and priority reads have finished. MUST NOT be called from inside
    // a job running on these pools. close()/destructor drain and join the workers.
    void     flush_pending();

    SsdStoreStats stats() const noexcept;

private:
    Status read_leaf_core(const Hash256& entry_hash,
                          void* ext_dst,
                          uint64_t ext_capacity,
                          RecurrentStateSnapshot* out,
                          uint64_t* out_payload_bytes);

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
