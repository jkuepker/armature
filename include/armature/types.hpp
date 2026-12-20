#pragma once

// include/armature/types.hpp — Pure C++20 backend-agnostic fundamental types & configs.
// Zero GPU, OS, or closed-enum model assumptions.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace armature {

// BLAKE3 256-bit content-addressed key / fingerprint.
using Hash256 = std::array<uint8_t, 32>;

// Canonical well-known model family string IDs (extensible: any string is valid).
namespace families {
inline constexpr std::string_view kUnknown     = "";
inline constexpr std::string_view kInkling2    = "inkling2";
inline constexpr std::string_view kQwen4       = "qwen4";
inline constexpr std::string_view kDeepSeekV41 = "deepseek_v41";
inline constexpr std::string_view kMuseGlimmer = "muse_glimmer";
inline constexpr std::string_view kNemoChonk   = "nemochonk";
} // namespace families

// Canonical well-known tokenizer kind string IDs (extensible: any string is valid).
namespace tokenizers {
inline constexpr std::string_view kUnknown          = "";
inline constexpr std::string_view kTiktokenO200k    = "tiktoken_o200k";
inline constexpr std::string_view kTiktokenQwen4    = "tiktoken_qwen4";
inline constexpr std::string_view kHfBpeQwen4       = "hf_bpe_qwen4";
inline constexpr std::string_view kHfBpeDeepSeekV41 = "hf_bpe_deepseek_v41";
inline constexpr std::string_view kHfBpeMuseGlimmer = "hf_bpe_muse_glimmer";
inline constexpr std::string_view kHfBpeNemoChonk   = "hf_bpe_nemochonk";
inline constexpr std::string_view kHfBpeGeneric     = "hf_bpe";
inline constexpr std::string_view kByteMock         = "byte_mock";
} // namespace tokenizers

// Stable numeric family IDs for binary SSD cache headers (open: third-party families hash to >= 0x8000).
inline uint16_t family_wire_id(std::string_view family) noexcept {
    if (family == families::kInkling2)    return 1;
    if (family == families::kQwen4)       return 2;
    if (family == families::kDeepSeekV41) return 3;
    if (family == families::kMuseGlimmer) return 4;
    if (family == families::kNemoChonk)   return 5;
    if (family.empty())                   return 0;
    // Deterministic FNV-1a fold into [0x8000, 0xFFFF] for external/custom families.
    uint32_t h = 2166136261u;
    for (unsigned char c : family) {
        h ^= c;
        h *= 16777619u;
    }
    return static_cast<uint16_t>(0x8000u | (h & 0x7FFFu));
}

enum class KVDtype : uint8_t {
    BF16              = 0,
    Q8_B32            = 1,
    WHT_KQ8B16_VQ8B32 = 2,
    WHT_KQ8B16_VQ4B32 = 3,
    FP8_E4M3          = 4,
    FP4_E2M1_G16      = 5,
};

enum class SpecMode : uint8_t {
    Off        = 0,
    SuffixOnly = 1,
    DSpark     = 2,
    Cascade    = 3,
    Mtp        = 4,
    DFlash     = 5,
    SoloSpec   = 6,
    Custom     = 255,
};

enum class FinishReason : uint8_t {
    None      = 0,
    Stop      = 1,
    Length    = 2,
    ToolCalls = 3,
    Cancelled = 4,
    Error     = 5,
};

enum class ErrorCode : int32_t {
    Ok              = 0,
    InvalidArgument = 1,
    IoError         = 2,
    FormatError     = 3,
    OutOfMemory     = 4,
    BackendError    = 5,
    ContextOverflow = 6,
    Cancelled       = 7,
    Unsupported     = 8,
    Busy            = 9,
};

struct Status {
    ErrorCode   code = ErrorCode::Ok;
    std::string message;

    bool ok() const noexcept { return code == ErrorCode::Ok; }
    static Status Ok() { return {}; }
    static Status Err(ErrorCode c, std::string msg) { return {c, std::move(msg)}; }
};

struct SamplingParams {
    float    temperature = 0.0f;  // 0.0 = strictly deterministic greedy (lowest-id tie break)
    float    top_p       = 1.0f;
    int32_t  top_k       = 0;
    float    min_p       = 0.0f;
    uint64_t seed        = 0;
    bool     has_seed    = false;
    uint32_t max_tokens  = 8192;
    uint32_t min_tokens  = 0;
    bool     ignore_eos  = false;
    std::vector<int32_t>                   stop_token_ids;
    std::vector<std::pair<int32_t, float>> logit_bias;
};

struct SpecConfig {
    SpecMode    mode                   = SpecMode::Off;
    std::string custom_mode_name;
    uint8_t     draft_tier             = 0;
    uint32_t    max_draft_k            = 7;
    bool        adaptive_cut           = true;
    float       fixed_cut              = 0.50f;
    float       per_step_tau           = 0.0f;
    bool        sampled_spec           = true;
    bool        use_open_verify        = true;
    uint32_t    suffix_min_ngram       = 6;
    uint32_t    suffix_confident_match = 24;
    uint32_t    suffix_max_k           = 16;
    uint32_t    suffix_cooldown_steps  = 16;
    bool        enable_head_screen     = true;
    std::string drafter_model_path;
    std::string drafter_precision;
    bool        drafter_suffix_bypass  = true;
};

struct EngineConfig {
    std::string model_path;
    std::string model_family;          // Empty => auto-detect from checkpoint
    std::string tokenizer_dir;
    std::string served_model_name;
    std::string ssd_cache_dir;
    uint64_t    ssd_cache_max_bytes    = 64ULL * 1024 * 1024 * 1024;
    uint64_t    ram_cache_max_bytes    = 8ULL * 1024 * 1024 * 1024;
    uint64_t    kv_budget_bytes        = 0;
    uint32_t    max_model_len          = 65536;
    uint32_t    max_num_seqs           = 16;
    uint32_t    prefill_chunk          = 4096;
    uint32_t    busy_chunk             = 2048;
    uint32_t    kv_page_tokens         = 256;
    uint32_t    ssd_io_threads         = 4;
    KVDtype     kv_dtype               = KVDtype::BF16;
    SpecConfig  spec                   = {};
    bool        enable_prefix_cache    = true;
    bool        enable_ring_snapshots  = true;
    bool        strict_rows_exact      = false;
    int32_t     device_id              = 0;
    uint32_t    tp_size                = 1;
    uint32_t    tp_rank                = 0;
    uint32_t    dp_size                = 1;
    uint32_t    ep_size                = 1;
    // Backend-specific key=value overrides (keeps EngineConfig free of vendor-specific fields).
    std::vector<std::pair<std::string, std::string>> backend_options;
};

struct RequestMetrics {
    uint32_t prompt_tokens      = 0;
    uint32_t cached_tokens      = 0;
    uint32_t completion_tokens  = 0;
    uint32_t reasoning_tokens   = 0;
    double   prompt_ms          = 0.0;
    double   decode_ms          = 0.0;
    double   ssd_load_ms        = 0.0;
    uint64_t ssd_read_bytes     = 0;
    uint32_t spec_proposed      = 0;
    uint32_t spec_accepted      = 0;
    uint32_t spec_steps         = 0;
};

} // namespace armature
