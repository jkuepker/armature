#pragma once

// include/armature/format.hpp — Frozen on-disk format contracts shared by every engine:
//   * STATOR01 / DYNAMO01 v1+v2 4096-B bundle header + 256-B tensor descriptors (byte-identical layouts)
//   * FITQ v1.0 container prefix (16 B) + header-JSON metadata
//   * HF safetensors prefix (8 B) + header-JSON tensor index
//
// Pure C++20 (standard library only). No GPU, OS, simdjson or fmt headers. Every parser takes IN-MEMORY
// bytes (std::span / std::string_view): callers pread/mmap the prefix + header themselves, then hand the
// bytes plus the true file size here. All length fields are bounds-checked BEFORE any allocation.
//
// File layout of a bundle (all little-endian):
//   [0 .. 4095]                              BundleHeader (4096 B)
//   [table_offset .. +table_bytes]           BundleTensorDesc[num_tensors] (256 B each)
//   [json_meta_offset .. +json_meta_bytes]   UTF-8 JSON metadata
//   [data_offset .. +data_bytes]             WIRED slab   (16 KiB aligned; tensors 128 B aligned)
//   [unwired_data_offset .. +unwired_bytes]  UNWIRED slab (v2 only; 16 KiB aligned; after wired slab)
//
// Model families / tokenizers are NOT closed enums here (AGENTS.md invariant 2): the header carries the
// raw wire values and BundleInfo maps them to armature's string IDs. NOTE: the numeric TokenizerKind
// spaces of STATOR01 and DYNAMO01 DIFFER (stator 4 = deepseek_v41, 5 = muse_glimmer; dynamo 4 =
// muse_glimmer), so the mapping is per-magic. Likewise `quant_kind` >= 13 and layout bit 4 are
// flavor-specific; the raw integers are preserved and per-flavor enums are provided below.

#include "armature/types.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace armature::format {

static_assert(std::endian::native == std::endian::little,
              "armature::format on-disk structs are little-endian; big-endian hosts are unsupported");

// ============================================================================
// Bundle constants
// ============================================================================
inline constexpr char     kStatorMagic[8]    = {'S', 'T', 'A', 'T', 'O', 'R', '0', '1'};
inline constexpr char     kDynamoMagic[8]    = {'D', 'Y', 'N', 'A', 'M', 'O', '0', '1'};
inline constexpr uint32_t kFormatVersionV1   = 1;
inline constexpr uint32_t kFormatVersionV2   = 2;
inline constexpr uint64_t kHeaderBytes       = 4096;
inline constexpr uint64_t kTensorDescBytes   = 256;
inline constexpr uint64_t kPageAlign         = 16384;  // 16 KiB page / O_DIRECT super-alignment
inline constexpr uint64_t kTensorAlign       = 128;    // 128 B tensor alignment
inline constexpr size_t   kNameMax           = 128;
inline constexpr uint64_t kMaxJsonMetaBytes  = 64ULL << 20;  // layout-validator cap on bundle JSON metadata

enum class BundleFlavor : uint8_t { Stator = 0, Dynamo = 1 };

// Per-flavor quantization ids stored in BundleTensorDesc::quant_kind (raw u16 is authoritative).
enum class StatorQuantKind : uint16_t {
    None = 0, NVFP4_G16 = 1, MXFP8_G32 = 2, P12_Lossless = 3, FP8_PerRow = 4, FP8_HeadScreen = 5,
    NVFP4_AWQ_GPTQ = 6, Affine4_G64 = 7, Affine8_G64 = 8, EXL3_MCG_K2 = 9, EXL3_MCG_K3 = 10,
    FP8_Block128 = 11, FP8_Embedding = 12, EXL3_V3_MUL1 = 13,
};
enum class DynamoQuantKind : uint16_t {
    None = 0, NVFP4_G16 = 1, MXFP8_G32 = 2, P12_Lossless = 3, FP8_PerRow = 4, FP8_HeadScreen = 5,
    NVFP4_AWQ_GPTQ = 6, Affine4_G64 = 7, Affine8_G64 = 8, EXL3_MCG_K2 = 9, EXL3_MCG_K3 = 10,
    FP8_Block128 = 11, FP8_Embedding = 12, DynamoQ_WHT_Int8 = 13, DynamoQ_WHT_Int4 = 14,
    DynamoQ_WHT_Int2 = 15, DynamoQ_Row_Int4 = 16, Fitq_Packed = 17, Fitq_Plain8 = 18, Fitq_Int8Row = 19,
};

// Layout flags (BundleTensorDesc::layout_flags). Bits 0..3 are common; bit 4 / 5 are flavor-specific.
inline constexpr uint8_t kLayoutRowMajor                  = 0;
inline constexpr uint8_t kLayoutTransposed                = 1u << 0;
inline constexpr uint8_t kLayoutDeinterleavedGU           = 1u << 1;
inline constexpr uint8_t kLayoutP12PlaneAB                = 1u << 2;
inline constexpr uint8_t kLayoutNaxTileSwizzled           = 1u << 3;
inline constexpr uint8_t kLayoutDynamoNaxNativePacked     = 1u << 4;  // DYNAMO01 only
inline constexpr uint8_t kLayoutStatorCutlassNvfp4Swizzle = 1u << 4;  // STATOR01 only
inline constexpr uint8_t kLayoutStatorFp8Block128ColMajor = 1u << 5;  // STATOR01 only

// Per-tensor flags (v2 only; ignored for v1).
inline constexpr uint32_t kTensorNone      = 0;
inline constexpr uint32_t kTensorUnwired   = 1u << 0;  // offsets relative to unwired_data_offset
inline constexpr uint32_t kTensorMtpModule = 1u << 1;

// ============================================================================
// Frozen packed structs
// ============================================================================
#pragma pack(push, 1)

// 192 B model-dimension block embedded in the header at offset 152 (interpreted by the owning engine).
struct BundleModelDims {
    uint32_t vocab_size_padded;
    uint32_t vocab_size_real;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t num_passes;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t sliding_window;
    uint32_t sconv_kernel;
    uint32_t attn_res_block_size;
    uint32_t num_experts;
    uint32_t top_k_experts;
    uint32_t intermediate_size;
    uint32_t gate_rank;
    uint32_t local_layer_mask;
    uint32_t nvfp4_layer_mask;
    uint32_t mxfp8_layer_mask;
    uint32_t dspark_num_layers;
    uint32_t dspark_intermediate;
    uint32_t dspark_markov_rank;
    uint32_t dspark_local_mask;
    uint32_t dspark_tap_visits[4];
    float    rms_norm_eps;
    float    qk_l2_clip;
    float    rel_l2_clip;
    float    log_scaling_n_floor;
    float    log_scaling_alpha;
    float    mlp_gate_softcap;
    float    mlp_up_softcap;
    float    route_scale;
    float    final_logit_softcap;
    float    dspark_rope_theta;
    uint32_t reserved[8];
};

struct BundleHeader {                        // offset  v1 meaning             v2 meaning
    char            magic[8];                //    0    "STATOR01"|"DYNAMO01"  same
    uint32_t        format_version;          //    8    1                      2
    uint32_t        header_size;             //   12    4096                   same
    uint8_t         weight_tier;             //   16
    uint8_t         draft_tier;              //   17
    uint16_t        model_family;            //   18    reserved (IGNORED)     family wire id (!= 0)
    uint32_t        flags;                   //   20
    uint32_t        num_tensors;             //   24
    uint32_t        tensor_desc_size;        //   28    256
    uint64_t        table_offset;            //   32
    uint64_t        table_bytes;             //   40
    uint64_t        json_meta_offset;        //   48
    uint64_t        json_meta_bytes;         //   56
    uint64_t        data_offset;             //   64    payload                WIRED slab offset
    uint64_t        data_bytes;              //   72    payload                WIRED slab bytes
    uint64_t        total_file_bytes;        //   80
    uint8_t         model_fp_blake3[32];     //   88
    uint8_t         source_sha256[32];       //  120
    BundleModelDims dims;                    //  152..343
    // ---- v2 fields carved from v1 padding. NEVER read when format_version == 1. ----
    uint64_t        unwired_data_offset;     //  344
    uint64_t        unwired_data_bytes;      //  352
    uint8_t         tokenizer_kind;          //  360    per-flavor numbering (see tokenizer_id())
    uint8_t         v2_reserved[7];          //  361    must be 0 in v2
    uint8_t         padding[4096 - 368];     //  368..4095
};

struct BundleTensorDesc {        // offset
    char     name[kNameMax];     //   0  NUL-terminated canonical tensor name
    uint16_t dtype;              // 128
    uint16_t quant_kind;         // 130
    uint8_t  ndim;               // 132  1..4
    uint8_t  layout_flags;       // 133
    uint16_t group_size;         // 134
    uint64_t shape[4];           // 136  unused dims = 0
    uint64_t data_offset;        // 168  relative to the tensor's slab
    uint64_t byte_length;        // 176
    uint64_t aux_offset;         // 184
    uint64_t aux_bytes;          // 192
    float    scalar_scale;       // 200
    uint32_t tensor_flags;       // 204  v1: ignored; v2: kTensor*
    uint64_t checksum_xxh64;     // 208  0 = unchecked
    uint8_t  reserved[40];       // 216  overlay for DynamoQMeta / FitqMeta
};

inline constexpr uint32_t kDynamoQMetaMagic = 0x314D5144u;  // 'DQM1'
inline constexpr uint32_t kFitqMetaMagic    = 0x314D5146u;  // 'FQM1'

struct DynamoQMeta {             // overlays BundleTensorDesc::reserved (offset 216)
    uint32_t magic;              // +0
    uint8_t  meta_version;       // +4
    uint8_t  bits;               // +5
    uint8_t  scale_dtype;        // +6
    uint8_t  rot_in_log2;        // +7
    uint8_t  rot_out_log2;       // +8
    uint8_t  sign_mode;          // +9
    uint8_t  pack_order;         // +10
    uint8_t  flags;              // +11
    uint64_t sign_seed;          // +12
    uint32_t sign_tensor_index;  // +20
    uint32_t act_group_id;       // +24
    float    calib_dkl;          // +28
    uint8_t  reserved[8];        // +32
};

struct FitqMeta {                // overlays BundleTensorDesc::reserved (offset 216)
    uint32_t magic;              // +0
    uint8_t  meta_version;       // +4
    uint8_t  code;               // +5  FitqCode
    uint16_t rot_in;             // +6
    uint16_t rot_out;            // +8
    uint16_t reserved_u16;       // +10 must be 0
    float    unit;               // +12
    uint32_t sign_tensor_index;  // +16
    uint8_t  reserved[20];       // +20 must be 0
};

// FITQ container prefix: "FITQ" | u32 version (=1) | u64 header_len H | H bytes of space-padded JSON.
struct FitqPrefix {
    char     magic[4];           // 0
    uint32_t version;            // 4
    uint64_t header_len;         // 8
};

// safetensors prefix: u64 N (little-endian) | N bytes of JSON | data section.
struct SafetensorsPrefix {
    uint64_t header_len;         // 0
};

#pragma pack(pop)

// ---- byte-exact proofs -----------------------------------------------------
static_assert(sizeof(BundleModelDims) == 192,                         "dims frozen");
static_assert(sizeof(BundleHeader) == 4096,                           "header frozen at 4096 B");
static_assert(sizeof(BundleHeader) == kHeaderBytes,                   "header frozen at 4096 B");
static_assert(offsetof(BundleHeader, magic)               ==   0,     "v1 layout");
static_assert(offsetof(BundleHeader, format_version)      ==   8,     "v1 layout");
static_assert(offsetof(BundleHeader, header_size)         ==  12,     "v1 layout");
static_assert(offsetof(BundleHeader, weight_tier)         ==  16,     "v1 layout");
static_assert(offsetof(BundleHeader, draft_tier)          ==  17,     "v1 layout");
static_assert(offsetof(BundleHeader, model_family)        ==  18,     "v1 reserved_u16 slot");
static_assert(offsetof(BundleHeader, flags)               ==  20,     "v1 layout");
static_assert(offsetof(BundleHeader, num_tensors)         ==  24,     "v1 layout");
static_assert(offsetof(BundleHeader, tensor_desc_size)    ==  28,     "v1 layout");
static_assert(offsetof(BundleHeader, table_offset)        ==  32,     "v1 layout");
static_assert(offsetof(BundleHeader, table_bytes)         ==  40,     "v1 layout");
static_assert(offsetof(BundleHeader, json_meta_offset)    ==  48,     "v1 layout");
static_assert(offsetof(BundleHeader, json_meta_bytes)     ==  56,     "v1 layout");
static_assert(offsetof(BundleHeader, data_offset)         ==  64,     "v1 layout");
static_assert(offsetof(BundleHeader, data_bytes)          ==  72,     "v1 layout");
static_assert(offsetof(BundleHeader, total_file_bytes)    ==  80,     "v1 layout");
static_assert(offsetof(BundleHeader, model_fp_blake3)     ==  88,     "v1 layout");
static_assert(offsetof(BundleHeader, source_sha256)       == 120,     "v1 layout");
static_assert(offsetof(BundleHeader, dims)                == 152,     "v1 layout");
static_assert(offsetof(BundleHeader, unwired_data_offset) == 344,     "v2 field in v1 padding");
static_assert(offsetof(BundleHeader, unwired_data_bytes)  == 352,     "v2 field in v1 padding");
static_assert(offsetof(BundleHeader, tokenizer_kind)      == 360,     "v2 field in v1 padding");
static_assert(offsetof(BundleHeader, v2_reserved)         == 361,     "v2 field in v1 padding");
static_assert(offsetof(BundleHeader, padding)             == 368,     "v2 padding start");

static_assert(offsetof(BundleModelDims, dspark_tap_visits) == 104,    "dims layout");
static_assert(offsetof(BundleModelDims, rms_norm_eps)      == 120,    "dims layout");
static_assert(offsetof(BundleModelDims, reserved)          == 160,    "dims layout");

static_assert(sizeof(BundleTensorDesc) == 256,                        "descriptor frozen");
static_assert(sizeof(BundleTensorDesc) == kTensorDescBytes,           "descriptor frozen");
static_assert(offsetof(BundleTensorDesc, name)           ==   0,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, dtype)          == 128,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, quant_kind)     == 130,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, ndim)           == 132,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, layout_flags)   == 133,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, group_size)     == 134,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, shape)          == 136,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, data_offset)    == 168,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, byte_length)    == 176,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, aux_offset)     == 184,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, aux_bytes)      == 192,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, scalar_scale)   == 200,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, tensor_flags)   == 204,      "v1 reserved_u32 slot");
static_assert(offsetof(BundleTensorDesc, checksum_xxh64) == 208,      "v1 layout");
static_assert(offsetof(BundleTensorDesc, reserved)       == 216,      "v1 layout");

static_assert(sizeof(DynamoQMeta) == 40,                              "DynamoQMeta fills reserved[40]");
static_assert(sizeof(FitqMeta) == 40,                                 "FitqMeta fills reserved[40]");
static_assert(offsetof(BundleTensorDesc, reserved) + sizeof(DynamoQMeta) == sizeof(BundleTensorDesc), "ends at 256");
static_assert(offsetof(BundleTensorDesc, reserved) + sizeof(FitqMeta) == sizeof(BundleTensorDesc),    "ends at 256");
static_assert(offsetof(DynamoQMeta, meta_version)      ==  4,         "overlay layout");
static_assert(offsetof(DynamoQMeta, rot_in_log2)       ==  7,         "overlay layout");
static_assert(offsetof(DynamoQMeta, flags)             == 11,         "overlay layout");
static_assert(offsetof(DynamoQMeta, sign_seed)         == 12,         "overlay layout");
static_assert(offsetof(DynamoQMeta, sign_tensor_index) == 20,         "overlay layout");
static_assert(offsetof(DynamoQMeta, act_group_id)      == 24,         "overlay layout");
static_assert(offsetof(DynamoQMeta, calib_dkl)         == 28,         "overlay layout");
static_assert(offsetof(DynamoQMeta, reserved)          == 32,         "overlay layout");
static_assert(offsetof(FitqMeta, code)                 ==  5,         "overlay layout");
static_assert(offsetof(FitqMeta, rot_in)               ==  6,         "overlay layout");
static_assert(offsetof(FitqMeta, rot_out)              ==  8,         "overlay layout");
static_assert(offsetof(FitqMeta, reserved_u16)         == 10,         "overlay layout");
static_assert(offsetof(FitqMeta, unit)                 == 12,         "overlay layout");
static_assert(offsetof(FitqMeta, sign_tensor_index)    == 16,         "overlay layout");
static_assert(offsetof(FitqMeta, reserved)             == 20,         "overlay layout");

static_assert(sizeof(FitqPrefix) == 16,                               "FITQ prefix frozen at 16 B");
static_assert(offsetof(FitqPrefix, version)    == 4,                  "FITQ prefix layout");
static_assert(offsetof(FitqPrefix, header_len) == 8,                  "FITQ prefix layout");
static_assert(sizeof(SafetensorsPrefix) == 8,                         "safetensors prefix frozen at 8 B");
static_assert(offsetof(SafetensorsPrefix, header_len) == 0,           "safetensors prefix layout");

// ============================================================================
// Little-endian helpers (independent of host struct layout)
// ============================================================================
constexpr uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
constexpr uint64_t read_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_le32(p)) | (static_cast<uint64_t>(read_le32(p + 4)) << 32);
}

// Overflow-safe `offset + bytes <= limit`.
constexpr bool range_within(uint64_t offset, uint64_t bytes, uint64_t limit) noexcept {
    return offset <= limit && bytes <= limit - offset;
}

// ============================================================================
// Bundle identity (family / tokenizer are string IDs; raw wire values preserved)
// ============================================================================
struct BundleInfo {
    std::string  path;                       // caller-owned; preserved by decode
    std::string  json_meta;                  // caller-owned; preserved by decode
    BundleFlavor flavor              = BundleFlavor::Dynamo;
    uint32_t     format_version      = 0;
    uint16_t     family_wire         = 0;    // raw header bytes 18..19 (v1: synthesized 1)
    std::string  family;                     // armature family string ("" if wire id is unknown)
    uint8_t      tokenizer_kind_raw  = 0;
    std::string  tokenizer;                  // armature tokenizer string ("" if unmapped)
    uint8_t      weight_tier         = 0;
    uint8_t      draft_tier          = 0;
    uint32_t     flags               = 0;
    uint64_t     wired_data_offset   = 0;
    uint64_t     wired_data_bytes    = 0;
    uint64_t     unwired_data_offset = 0;
    uint64_t     unwired_data_bytes  = 0;
    uint64_t     total_file_bytes    = 0;
    Hash256      model_fp{};
};

// Flavor-aware reverse of armature::family_wire_id ("" for unassigned ids). The two engines' historical
// ModelFamily numberings agree on 1 = inkling2 and 2 = qwen4 and DIVERGE after that:
//   STATOR01: 3 = deepseek_v41, 4 = muse_glimmer, 5 = nemochonk
//   DYNAMO01: 3 = muse_glimmer (4, 5 and above unassigned)
std::string_view family_from_wire_id(BundleFlavor flavor, uint16_t wire) noexcept;

// Source-compatible overload: the STATOR01 numbering (== armature::family_wire_id for the five built-ins).
std::string_view family_from_wire_id(uint16_t wire) noexcept;

// Per-flavor TokenizerKind byte -> armature tokenizers:: string ("" for 0 / unmapped values).
std::string_view tokenizer_id(BundleFlavor flavor, uint8_t kind) noexcept;

// Validates a raw header and decodes identity + slab geometry.
//   Common (exactly the v1 validator, never stricter for v1): magic is STATOR01 or DYNAMO01,
//     header_size == 4096, tensor_desc_size == 256, data_offset % 16 KiB == 0,
//     data_offset + data_bytes <= total_file_bytes (overflow-safe).
//   v1: family = inkling2, tokenizer = tiktoken_o200k, unwired = {0,0}; bytes 18..19 and 344..4095 ignored.
//   v2: model_family != 0, tokenizer_kind != 0, data_bytes 16 KiB aligned, v2_reserved zero, unwired slab
//     aligned / after the wired slab / in bounds, unwired_data_offset == 0 when unwired_data_bytes == 0.
//   Any other format_version => ErrorCode::Unsupported.
// `out->path` / `out->json_meta` are preserved. On error `*out` is untouched.
Status decode_bundle_header(const BundleHeader& h, BundleInfo* out);

// Same, from raw file bytes (needs >= 4096 bytes; copies into a local header, no aliasing).
Status decode_bundle_header_bytes(std::span<const uint8_t> bytes, BundleInfo* out);

// Stricter, separate layout validator (NOT applied to v1 loads by default): runs decode_bundle_header
// then checks table_bytes == num_tensors * 256, table/json ranges in file, after the header, mutually
// disjoint, ending at or before data_offset, and json_meta_bytes <= kMaxJsonMetaBytes.
Status validate_bundle_layout(const BundleHeader& h);

// Validates one tensor descriptor against the slab sizes: NUL-terminated non-empty name, ndim 1..4,
// unused shape dims zero, data/aux ranges inside the selected slab (v2 kTensorUnwired selects the
// unwired slab), data_offset 128 B aligned.
Status validate_tensor_desc(const BundleTensorDesc& d, const BundleInfo& info);

// Overlay accessors (memcpy from BundleTensorDesc::reserved) + sanity checks.
DynamoQMeta dynamoq_meta(const BundleTensorDesc& d) noexcept;
FitqMeta    fitq_meta(const BundleTensorDesc& d) noexcept;
Status      validate_fitq_meta(const BundleTensorDesc& d, uint32_t num_tensors);

// ============================================================================
// FITQ v1.0 container metadata (header-only; payload is never touched)
// ============================================================================
inline constexpr uint64_t kFitqMaxHeaderBytes = 128ULL << 20;
inline constexpr uint64_t kFitqPartAlign      = 64;
inline constexpr uint64_t kFitqPrefixBytes    = 16;

enum class FitqCode : uint8_t {
    Unknown = 0, T2 = 1, T2p5 = 2, T3 = 3, T3p5 = 4, T4 = 5, T5 = 6, T6 = 7,
    Plain8 = 8, Int8Row = 9, Bf16 = 10, I64 = 11, SignBits = 12,
};

// PackedRow = FITQ "packedrow" (P31 row-streamed trellis: parts `streams` + `scale`, shape [R, d], d % 32 == 0).
enum class FitqRecordKind : uint8_t { Unknown = 0, Packed = 1, Plain8 = 2, Int8Row = 3, Exact = 4, Signs = 5,
                                      PackedRow = 6 };

// Trellis code table (FITQ FORMAT.md §6.6). The first seven fields are the container-level constants that
// record validation uses; the split-trellis geometry (coarse/fine rings, multipliers) is shared with the
// kernels of dynamo / magneto (identical in both) so neither has to duplicate the table.
struct FitqCodeSpec {
    FitqCode    code;
    const char* name;
    uint32_t    V;          // values per step (4)
    uint32_t    L;          // window bits
    uint32_t    kS;         // bits per 4-value step (kS_c + 4 * f_bits for split codes)
    uint32_t    W;          // u32 words per 16x16 tile (W_c + W_f)
    int32_t     centre256;  // centre = centre256 / 256.0
    // ---- split-trellis geometry (0 / false for the monolithic SyAv codes t2, t2p5, t3) ----
    uint32_t    kS_c   = 0;      // coarse bits per step
    uint32_t    f_bits = 0;      // fine bits per weight (2 / 3 / 4)
    bool        is_q2  = false;  // t3p5 only (coarse_q2); t4/t5/t6 use coarse_q3
    uint32_t    sc     = 0;      // coarse multiplier
    uint32_t    delta  = 0;      // fine multiplier
    uint32_t    W_c    = 0;      // coarse u32 words per 16x16 tile (== W for monolithic codes)
    uint32_t    W_f    = 0;      // fine u32 words per 16x16 tile

    constexpr bool   is_split() const noexcept { return f_bits > 0; }
    constexpr double centre() const noexcept { return static_cast<double>(centre256) / 256.0; }
};

inline constexpr FitqCodeSpec kFitqCodeSpecs[7] = {
    //                                                       kS_c f  q2     sc dl  W_c W_f
    {FitqCode::T2,   "t2",   4, 32,  8, 16, 32347, 0, 0, false, 0, 0, 16,  0},
    {FitqCode::T2p5, "t2p5", 4, 32, 10, 20, 32347, 0, 0, false, 0, 0, 20,  0},
    {FitqCode::T3,   "t3",   4, 32, 12, 24, 32347, 0, 0, false, 0, 0, 24,  0},
    {FitqCode::T3p5, "t3p5", 4, 24, 14, 28,  5376, 6, 2, true,  1, 4, 12, 16},
    {FitqCode::T4,   "t4",   4, 32, 16, 32,  7296, 8, 2, false, 1, 4, 16, 16},
    {FitqCode::T5,   "t5",   4, 32, 20, 40, 29312, 8, 3, false, 4, 7, 16, 24},
    {FitqCode::T6,   "t6",   4, 32, 24, 48, 28800, 8, 4, false, 4, 3, 16, 32},
};

namespace detail {
constexpr bool fitq_specs_consistent() noexcept {
    for (uint32_t i = 0; i < 7; ++i) {
        const FitqCodeSpec& s = kFitqCodeSpecs[i];
        if (static_cast<uint32_t>(s.code) != i + 1 || s.V != 4 || s.W != s.W_c + s.W_f || s.L > 32) return false;
        if (s.is_split()) {
            if (s.kS != s.kS_c + 4 * s.f_bits || s.W_c != 2 * s.kS_c || s.W_f != 8 * s.f_bits) return false;
            if (s.sc == 0 || s.delta == 0 || s.W != s.kS * 2) return false;
        } else if (s.W != 2 * s.kS || s.W_c != s.W || s.W_f != 0 || s.kS_c != 0 || s.sc != 0 || s.delta != 0 ||
                   s.is_q2) {
            return false;
        }
    }
    return true;
}
} // namespace detail
static_assert(detail::fitq_specs_consistent(), "FITQ code table internally inconsistent");

constexpr const FitqCodeSpec* fitq_code_spec(FitqCode c) noexcept {
    const auto i = static_cast<uint32_t>(c);
    return (i >= 1 && i <= 7) ? &kFitqCodeSpecs[i - 1] : nullptr;
}
constexpr FitqCode fitq_code_from_name(std::string_view name) noexcept {
    for (const auto& s : kFitqCodeSpecs) {
        if (name == s.name) return s.code;
    }
    return FitqCode::Unknown;
}

// u32 words in one trellis ring of `nvals = 32 * m` values (a full 16x16 tile is nvals = 256 -> spec.W; a
// packedrow tail ring is nvals = d % 256). Returns 0 for nvals == 0 or nvals % 32 != 0.
constexpr uint32_t fitq_ring_words(const FitqCodeSpec& s, uint32_t nvals) noexcept {
    if (nvals == 0 || (nvals % 32) != 0) return 0;
    const uint64_t steps = nvals / s.V;
    if (s.is_split()) {
        const uint64_t wc = (steps * s.kS_c + 31) / 32;
        const uint64_t wf = (static_cast<uint64_t>(nvals) * s.f_bits + 31) / 32;
        return static_cast<uint32_t>(wc + wf);
    }
    return static_cast<uint32_t>((steps * s.kS + 31) / 32);
}

// u32 words in one `packedrow` row of width `d` (d % 32 == 0, else 0): full 256-value rings + one tail ring.
constexpr uint64_t fitq_packedrow_stride_words(const FitqCodeSpec& s, uint32_t d) noexcept {
    if (d == 0 || (d % 32) != 0) return 0;
    const uint32_t tail = d % 256;
    return static_cast<uint64_t>(d / 256) * s.W + (tail > 0 ? fitq_ring_words(s, tail) : 0);
}

struct FitqPartRec {
    std::string name;
    uint64_t    offset = 0;  // relative to data_start (16 + header_len), 64 B aligned
    uint64_t    nbytes = 0;
};

struct FitqRecord {
    std::string              name;
    FitqRecordKind           kind = FitqRecordKind::Unknown;
    FitqCode                 code = FitqCode::Unknown;
    int32_t                  layer = -1;
    std::string              role;
    std::string              kind_raw;
    std::string              code_raw;
    std::vector<uint64_t>    shape;
    float                    unit = 1.0f;
    uint32_t                 rot_in = 1, rot_out = 1;
    std::string              sign_in;
    bool                     has_sign_in = false;         // packed / plain8: `sign_in` was a string (not null)
    // packed / packedrow redundant code metadata (validated against the code table; zero otherwise):
    std::string              effort;
    double                   centre = 0.0;
    uint32_t                 L = 0, kS = 0, V = 0;
    uint64_t                 signs_n = 0;
    uint32_t                 signs_block = 0;
    std::string              exact_dtype;
    uint32_t                 exact_elem_bytes = 0;
    std::string              tensor_sha256;
    std::vector<FitqPartRec> parts;                       // sorted by part name
    int32_t                  primary = -1, s_row = -1, out_signs = -1;  // indices into `parts`
    bool                     is_unknown = false;          // forward-compat record (unknown kind/key/part/code/dtype)
    std::string              unknown_reason;
};

struct FitqSourceFile {
    std::string name;
    uint64_t    bytes = 0;
    std::string sha256;  // 64 lowercase hex
};

struct FitqMetaSummary {
    std::string snapshot, activation_route;
    std::string signature, weights_sha256;               // 64 lowercase hex (format-checked, hashes NOT recomputed)
    std::string model_type, model_config_sha256;
    bool        model_type_from_config = false;  // model_type came from meta.model.config.model_type (fallback)
    std::string names_layers, names_experts, names_embedding, names_head;
    std::vector<std::string> source_files;                // names only (kept for compatibility)
    std::vector<FitqSourceFile> source_file_entries;      // {name, bytes, sha256}, same order
    bool        partial = false;
    bool        has_drafter = false;
    std::string drafter_target_model_type, drafter_target_config_sha256, drafter_target_weights_sha256;
    std::string drafter_linear;
};

struct FitqParseOptions {
    bool allow_partial = false;  // meta.partial != null
    bool allow_overlap = false;  // tolerate overlapping part spans
    // FORMAT.md §3.3 canonical layout (magneto's reader): visiting records by name and parts by name, every
    // part offset must equal align64(previous part end) exactly (first = 0); skipped bytes are reported in
    // FitqInfo::gaps so callers can verify they are zero. Implies !allow_overlap.
    bool strict_layout = false;
    // Recognize `packedrow` records (FitqRecordKind::PackedRow, hard errors when malformed). OFF by default:
    // consumers whose kind switches predate PackedRow (dynamo) keep seeing `packedrow` as a forward-compat
    // unknown record, exactly as before. magneto turns this on.
    bool accept_packedrow = false;
    // Refuse `packed` records with rot_in > 4096 or rot_out > 128 (engine kernel block limits).
    bool enforce_engine_blocks = false;
};

// Half-open byte range [begin, end).
struct JsonSpan {
    uint64_t begin = 0, end = 0;
    constexpr uint64_t size() const noexcept { return end - begin; }
};

// Raw header-JSON byte spans, as ABSOLUTE offsets into the `bytes` buffer handed to parse_fitq (i.e. they
// already include the 16-byte prefix). They let callers hash the exact header bytes without a second scanner:
//   weights_sha256 = SHA256('{"tensor_sha256":' + tensor_sha256_json + ',"tensors":' + tensors_json + '}')
//   signature      = SHA256(json text with the 64 bytes at signature_hex zeroed to '0')
struct FitqRawSpans {
    JsonSpan json_text;           // trimmed header JSON (no trailing space padding): [16, 16 + json_len)
    JsonSpan meta_json;           // value of root "meta"
    JsonSpan tensors_json;        // value of root "tensors"
    JsonSpan tensor_sha256_json;  // value of meta."tensor_sha256"
    JsonSpan weights_sha256_hex;  // the 64 hex digits of meta."weights_sha256" (inside the quotes)
    JsonSpan signature_hex;       // the 64 hex digits of meta."signature"      (inside the quotes)
};

struct FitqInfo {
    uint64_t                file_bytes   = 0;
    uint64_t                header_bytes = 0;  // H
    uint64_t                data_start   = 0;  // 16 + H
    uint64_t                payload_end  = 0;  // relative to data_start
    FitqMetaSummary         meta;
    FitqRawSpans            raw;
    std::vector<FitqRecord> records;           // sorted by name
    std::vector<JsonSpan>   gaps;              // strict_layout only: skipped payload ranges, relative to data_start

    const FitqRecord* find(std::string_view name) const noexcept;
};

// Locates the value of member `key` of the JSON object whose '{' is at text[obj_begin]. String / escape /
// bracket aware; scans only (does not validate), so run it on text parse_fitq already accepted. Member keys
// are compared after decoding simple and \uXXXX escapes. Returns false if the member is absent or the text is
// truncated. On success `*out` is the value's [begin, end) range within `text`.
bool find_json_member_span(std::string_view text, size_t obj_begin, std::string_view key, JsonSpan* out) noexcept;

// Validates the 16-byte prefix against the true file size BEFORE any allocation:
//   magic "FITQ", version == 1, 0 < H <= 128 MiB, (16 + H) % 64 == 0, 16 + H <= file_bytes.
Status parse_fitq_prefix(std::span<const uint8_t> bytes, uint64_t file_bytes, uint64_t* header_len);

// Full header parse. `bytes` must hold at least prefix + header (16 + H bytes); the payload need not be
// present. Checks: minimal space padding, printable ASCII JSON, exactly {format,version,meta,tensors},
// meta shape (names, signature/weights_sha256 hex, tensor_sha256 1:1), per-kind record part sizes,
// 64 B part alignment, in-file / non-overlapping spans, 16 + H + payload_end == file_bytes, sign_in
// cross-references. Known kinds: packed, plain8, int8row, exact, signs (+ packedrow when opts.accept_packedrow). Duplicate keys are
// rejected at EVERY nesting depth (<= 128). Unknown kinds/codes/dtypes/keys/parts yield `is_unknown` records
// (forward compat); malformed KNOWN records are hard errors. Signature / SHA-256 values are not recomputed
// here; `FitqInfo::raw` exposes the exact header byte spans needed to recompute them.
// Integers beyond 64 bits in free-form meta.model.config are accepted when the simdjson in use supports
// `number_as_string` (>= 4.x); older simdjson releases fail the parse. Typed fields never accept them.
Status parse_fitq(std::span<const uint8_t> bytes, uint64_t file_bytes, const FitqParseOptions& opts,
                  FitqInfo* out);

// ============================================================================
// safetensors metadata (header-only)
// ============================================================================
enum class SafetensorsDType : uint8_t {
    BOOL = 0, U8 = 1, I8 = 2, U16 = 3, I16 = 4, U32 = 5, I32 = 6, U64 = 7, I64 = 8,
    F16 = 9, BF16 = 10, F32 = 11, F64 = 12, F8_E4M3 = 13, F8_E5M2 = 14, Unknown = 255,
};

constexpr std::string_view safetensors_dtype_name(SafetensorsDType dt) noexcept {
    switch (dt) {
        case SafetensorsDType::BOOL:    return "BOOL";
        case SafetensorsDType::U8:      return "U8";
        case SafetensorsDType::I8:      return "I8";
        case SafetensorsDType::U16:     return "U16";
        case SafetensorsDType::I16:     return "I16";
        case SafetensorsDType::U32:     return "U32";
        case SafetensorsDType::I32:     return "I32";
        case SafetensorsDType::U64:     return "U64";
        case SafetensorsDType::I64:     return "I64";
        case SafetensorsDType::F16:     return "F16";
        case SafetensorsDType::BF16:    return "BF16";
        case SafetensorsDType::F32:     return "F32";
        case SafetensorsDType::F64:     return "F64";
        case SafetensorsDType::F8_E4M3: return "F8_E4M3";
        case SafetensorsDType::F8_E5M2: return "F8_E5M2";
        case SafetensorsDType::Unknown: return "";
    }
    return "";
}

// Returns Unknown for anything not listed (callers MUST fail the load).
constexpr SafetensorsDType parse_safetensors_dtype(std::string_view s) noexcept {
    for (uint8_t i = 0; i <= static_cast<uint8_t>(SafetensorsDType::F8_E5M2); ++i) {
        const auto dt = static_cast<SafetensorsDType>(i);
        if (safetensors_dtype_name(dt) == s) return dt;
    }
    return SafetensorsDType::Unknown;
}

constexpr size_t safetensors_dtype_size(SafetensorsDType dt) noexcept {
    switch (dt) {
        case SafetensorsDType::BOOL:
        case SafetensorsDType::U8:
        case SafetensorsDType::I8:
        case SafetensorsDType::F8_E4M3:
        case SafetensorsDType::F8_E5M2: return 1;
        case SafetensorsDType::U16:
        case SafetensorsDType::I16:
        case SafetensorsDType::F16:
        case SafetensorsDType::BF16:    return 2;
        case SafetensorsDType::U32:
        case SafetensorsDType::I32:
        case SafetensorsDType::F32:     return 4;
        case SafetensorsDType::U64:
        case SafetensorsDType::I64:
        case SafetensorsDType::F64:     return 8;
        case SafetensorsDType::Unknown: return 0;
    }
    return 0;
}

inline constexpr uint64_t kSafetensorsMaxHeaderBytes = 100ULL << 20;  // 100 MiB

struct SafetensorsTensorInfo {
    std::string           name;
    SafetensorsDType      dtype      = SafetensorsDType::Unknown;
    std::vector<uint64_t> shape;
    uint64_t              data_begin = 0;  // relative to the data section
    uint64_t              data_end   = 0;  // exclusive
    uint64_t              file_offset = 0; // absolute: 8 + N + data_begin

    uint64_t nbytes() const noexcept { return data_end - data_begin; }
};

struct SafetensorsInfo {
    uint64_t                                         file_bytes   = 0;
    uint64_t                                         header_bytes = 0;  // N
    uint64_t                                         data_offset  = 0;  // 8 + N
    std::vector<SafetensorsTensorInfo>               tensors;           // sorted by (data_begin, data_end, name)
    std::vector<std::pair<std::string, std::string>> metadata;          // "__metadata__" in file order

    const SafetensorsTensorInfo* find(std::string_view name) const noexcept;
};

// 0 < N <= 100 MiB and N <= file_bytes - 8, validated BEFORE any allocation.
Status parse_safetensors_prefix(std::span<const uint8_t> bytes, uint64_t file_bytes, uint64_t* header_len);

// Full header parse over `bytes` (>= 8 + N bytes; the data section need not be present).
// Hard errors: bad lengths, malformed JSON, non-object root/tensor, duplicate names, unknown dtype string,
// non-string __metadata__ values, shape / data_offsets of wrong type, end < begin, end > data section,
// numel * dtype_size overflow or mismatch with end - begin, overlapping ranges.
Status parse_safetensors(std::span<const uint8_t> bytes, uint64_t file_bytes, SafetensorsInfo* out);

} // namespace armature::format
