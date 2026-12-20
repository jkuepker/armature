#pragma once

// include/armature/engine.hpp — Coarse Engine facade, parameterized OpenAI/Prometheus contracts,
// Suffix Automaton, and AdaptiveSpecState.

#include "armature/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace armature {

struct GenerationRequest {
    uint64_t                           request_id  = 0;
    std::vector<int32_t>               prompt_tokens;
    SamplingParams                     sampling;
    std::string                        json_schema;
    bool                               stream      = true;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
};

struct TokenStreamEvent {
    std::vector<int32_t> token_ids;
    FinishReason         finish_reason = FinishReason::None;
    RequestMetrics       metrics;
    std::string          error_message;
};

using TokenCallback = std::function<void(const TokenStreamEvent&)>;

struct LogprobEntry {
    int32_t token_id = 0;
    float   logprob  = 0.0f;
    int32_t rank     = 0;
};

struct PromptLogprobsResult {
    std::vector<int32_t>                   prompt_token_ids;
    std::vector<std::vector<LogprobEntry>> rows;
    double                                 eval_ms = 0.0;
};

// Generic backend-specific Prometheus metric entry (eliminates per-engine struct drift).
struct ExtraMetric {
    std::string name;         // Suffix appended after "<metric_prefix>_" (or full name if contains ':')
    std::string type = "gauge"; // "gauge" | "counter"
    std::string help;
    std::string labels;       // Optional Prometheus label set without outer braces, e.g. arch="qwen4"
    double      value    = 0.0;
    bool        is_int   = false;
    uint64_t    int_val  = 0;
};

// Snapshot serialized verbatim by `GET /metrics`.
// CRITICAL CONTRACT: When `spec_enabled == false`, `vllm:spec_decode_*` lines MUST BE OMITTED
// so `localeval` (`absent_is_off: True`) classifies the lane as plain!
struct PrometheusSnapshot {
    std::string metric_prefix = "armature"; // e.g. "magneto" | "dynamo" | "stator" | custom

    // Always-emitted vLLM-compatible gauges & counters:
    uint64_t requests_running         = 0;
    uint64_t requests_waiting         = 0;
    uint64_t prompt_tokens_total      = 0;
    uint64_t generation_tokens_total  = 0;
    uint64_t prefix_cache_hits_total  = 0;
    uint64_t prefix_cache_queries_tot = 0;

    // Conditional vLLM spec counters (emitted ONLY when spec_enabled == true):
    bool     spec_enabled             = false;
    uint64_t spec_draft_tokens_total  = 0;
    uint64_t spec_accepted_total      = 0;
    uint64_t spec_drafts_total        = 0;

    // Shared engine-prefixed telemetry (`<metric_prefix>_*`):
    uint64_t suffix_draft_tokens_tot  = 0;
    uint64_t suffix_accepted_tot      = 0;
    uint64_t ssd_cache_hits_total     = 0;
    uint64_t ssd_cache_read_bytes_tot = 0;
    double   ssd_cache_read_secs_tot  = 0.0;
    uint64_t kv_pages_used            = 0;
    uint64_t kv_pages_total           = 0;
    double   gpu_step_seconds_sum     = 0.0;
    uint64_t gpu_step_count           = 0;
    double   ple_gather_seconds       = -1.0; // < 0 => omitted

    // Open-ended backend-specific telemetry (e.g. hip_graph_hits_total, vram_used_bytes, dp_size):
    std::vector<ExtraMetric> extra_metrics;
};

struct SlotStatus {
    uint32_t id             = 0;
    bool     is_processing  = false;
    uint32_t n_ctx          = 0;
    uint32_t prompt_tokens  = 0;
    uint32_t cached_tokens  = 0;
    uint32_t decoded_tokens = 0;
};

struct ExtraField {
    std::string key;
    std::string value;
    bool        is_raw_json = false; // true => emit value verbatim (bool/number/object)
};

struct ServerInfo {
    std::string model_id;
    std::string model_root;
    std::string system_fingerprint;
    std::string git_sha;
    std::string weight_tier;
    std::string draft_tier;
    std::string kv_dtype;
    std::string spec_mode;
    std::string model_family;
    std::string owned_by              = "armature";
    uint32_t    bundle_format_version = 0;
    uint32_t    max_model_len         = 65536;
    uint32_t    max_num_seqs          = 16;
    uint32_t    prefill_chunk         = 4096;
    uint32_t    busy_chunk            = 2048;
    uint32_t    spec_max_k            = 7;
    uint32_t    tp_size               = 1;
    uint32_t    dp_size               = 1;
    uint32_t    ep_size               = 1;
    bool        ssd_cache_on          = false;
    std::vector<ExtraField> extra_fields; // e.g. device_name, gcn_arch, cuda_graphs_on, dflash_prec
};

class SuffixAutomaton {
public:
    virtual ~SuffixAutomaton() = default;

    static std::unique_ptr<SuffixAutomaton> create(uint32_t min_ngram = 6,
                                                   uint32_t confident_match = 24,
                                                   uint32_t max_copy_k = 16,
                                                   uint32_t cooldown_steps = 16);

    virtual void     reset() = 0;
    virtual void     ingest(const int32_t* tokens, size_t count) = 0;
    virtual uint32_t propose(int32_t* out_draft_ids, uint32_t max_k) const = 0;
    virtual void     record_outcome(uint32_t proposed, uint32_t accepted) = 0;
    virtual size_t   last_match_len() const noexcept { return 0; }
};

struct AdaptiveSpecState {
    double   t1_ms_ema   = 10.0;
    double   row_slope_r = 0.16;
    float    current_cut = 0.50f;
    uint64_t samples     = 0;

    void  update(uint32_t verify_rows, double verify_ms) noexcept;
    float recommended_cut(const SpecConfig& cfg) const noexcept;
};

// Coarse GPU-backend facade: implement this single class to plug any GPU engine into Armature.
class Engine {
public:
    virtual ~Engine() = default;

    virtual std::string family() const = 0;

    virtual Status start() = 0;
    virtual void   stop() = 0;
    virtual bool   is_ready() const noexcept = 0;

    virtual Status submit(GenerationRequest req, TokenCallback on_event) = 0;

    virtual Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                        uint32_t top_k,
                                        PromptLogprobsResult* out) = 0;

    virtual Status set_runtime_ab_flags(bool spec_enabled,
                                        bool head_screen_enabled,
                                        float cut_override) {
        (void)spec_enabled;
        (void)head_screen_enabled;
        (void)cut_override;
        return Status::Err(ErrorCode::Unsupported, "runtime A/B flags unsupported by backend");
    }

    virtual PrometheusSnapshot      metrics_snapshot() const = 0;
    virtual std::vector<SlotStatus> slots_status() const = 0;
    virtual ServerInfo              server_info() const = 0;
};

} // namespace armature
