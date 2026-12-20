// src/format/bundle_header.cpp — STATOR01 / DYNAMO01 v1+v2 header validation, identity decode,
// layout + tensor-descriptor validators, and per-tensor overlay accessors.
//
// v1 runs EXACTLY the original dynamo v0.18.0 header checks — never stricter — so every existing
// Inkling bundle keeps loading without repacking. Bytes 18..19 and 344..4095 are IGNORED for v1.
// Every offset/length relation uses the overflow-safe `range_within` (never `offset + bytes`).

#include "armature/format.hpp"

#include <cstring>
#include <string>

namespace armature::format {

namespace {

Status format_error(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "decode_bundle_header: " + msg);
}

bool all_zero(const uint8_t* p, size_t n) noexcept {
    uint8_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc |= p[i];
    return acc == 0;
}

Status layout_error(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "validate_bundle_layout: " + msg);
}

Status desc_error(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "validate_tensor_desc: " + msg);
}

} // namespace

std::string_view family_from_wire_id(BundleFlavor flavor, uint16_t wire) noexcept {
    // 1 / 2 are shared; 3+ DIVERGE between the two engines' historical ModelFamily enums:
    //   STATOR01: 3 = deepseek_v41, 4 = muse_glimmer, 5 = nemochonk
    //   DYNAMO01: 3 = muse_glimmer  (4+ unassigned)
    const bool stator = flavor == BundleFlavor::Stator;
    switch (wire) {
        case 1: return families::kInkling2;
        case 2: return families::kQwen4;
        case 3: return stator ? families::kDeepSeekV41 : families::kMuseGlimmer;
        case 4: return stator ? families::kMuseGlimmer : families::kUnknown;
        case 5: return stator ? families::kNemoChonk : families::kUnknown;
        default: return families::kUnknown;
    }
}

std::string_view family_from_wire_id(uint16_t wire) noexcept {
    return family_from_wire_id(BundleFlavor::Stator, wire);
}

std::string_view tokenizer_id(BundleFlavor flavor, uint8_t kind) noexcept {
    // 1..3 are shared; 4+ DIVERGE between the two engines' historical enums.
    switch (kind) {
        case 1: return tokenizers::kTiktokenO200k;
        case 2: return tokenizers::kTiktokenQwen4;
        case 3: return tokenizers::kHfBpeQwen4;
        case 4: return flavor == BundleFlavor::Stator ? tokenizers::kHfBpeDeepSeekV41
                                                      : tokenizers::kHfBpeMuseGlimmer;
        case 5: return flavor == BundleFlavor::Stator ? tokenizers::kHfBpeMuseGlimmer
                                                      : tokenizers::kUnknown;
        default: return tokenizers::kUnknown;
    }
}

Status decode_bundle_header(const BundleHeader& h, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "decode_bundle_header: null out");
    }

    // ---- Common checks (the v1 validator, verbatim semantics) ----
    const bool is_stator = std::memcmp(h.magic, kStatorMagic, sizeof(kStatorMagic)) == 0;
    const bool is_dynamo = std::memcmp(h.magic, kDynamoMagic, sizeof(kDynamoMagic)) == 0;
    if (!is_stator && !is_dynamo) {
        return format_error("bad magic (expected \"STATOR01\" or \"DYNAMO01\")");
    }
    if (h.header_size != kHeaderBytes || h.tensor_desc_size != kTensorDescBytes) {
        return format_error("bad sizes (header_size must be 4096, tensor_desc_size 256)");
    }
    if ((h.data_offset % kPageAlign) != 0) {
        return format_error("wired slab align (data_offset % 16 KiB != 0)");
    }
    if (!range_within(h.data_offset, h.data_bytes, h.total_file_bytes)) {
        return format_error("wired slab bounds (data_offset + data_bytes > total_file_bytes)");
    }

    BundleInfo info{};
    info.path             = out->path;
    info.json_meta        = out->json_meta;
    info.flavor           = is_stator ? BundleFlavor::Stator : BundleFlavor::Dynamo;
    info.format_version   = h.format_version;
    info.weight_tier      = h.weight_tier;
    info.draft_tier       = h.draft_tier;
    info.flags            = h.flags;
    info.total_file_bytes = h.total_file_bytes;
    std::memcpy(info.model_fp.data(), h.model_fp_blake3, info.model_fp.size());

    switch (h.format_version) {
        case kFormatVersionV1:
            // Bytes 18..19 and 344..4095 are ignored: every v1 bundle is Inkling2 with no unwired slab.
            info.family_wire         = 1;
            info.family              = std::string(families::kInkling2);
            info.tokenizer_kind_raw  = 1;
            info.tokenizer           = std::string(tokenizers::kTiktokenO200k);
            info.wired_data_offset   = h.data_offset;
            info.wired_data_bytes    = h.data_bytes;
            info.unwired_data_offset = 0;
            info.unwired_data_bytes  = 0;
            break;

        case kFormatVersionV2: {
            if (h.model_family == 0 || h.tokenizer_kind == 0) {
                return format_error("v2 identity (model_family and tokenizer_kind must be non-zero)");
            }
            if ((h.data_bytes % kPageAlign) != 0) {
                return format_error("wired size align (data_bytes % 16 KiB != 0)");
            }
            if (!all_zero(h.v2_reserved, sizeof(h.v2_reserved))) {
                return format_error("v2_reserved bytes 361..367 must be zero");
            }
            if (h.unwired_data_bytes != 0) {
                if ((h.unwired_data_offset % kPageAlign) != 0 || (h.unwired_data_bytes % kPageAlign) != 0) {
                    return format_error("unwired align (offset/bytes % 16 KiB != 0)");
                }
                // Cannot overflow: range_within(data_offset, data_bytes, total) held above.
                if (h.unwired_data_offset < h.data_offset + h.data_bytes) {
                    return format_error("slabs overlap (unwired slab must start after the wired slab)");
                }
                if (!range_within(h.unwired_data_offset, h.unwired_data_bytes, h.total_file_bytes)) {
                    return format_error("unwired bounds (unwired_data_offset + unwired_data_bytes > total_file_bytes)");
                }
            } else if (h.unwired_data_offset != 0) {
                return format_error("unwired_data_offset must be 0 when unwired_data_bytes == 0");
            }
            info.family_wire         = h.model_family;
            info.family              = std::string(family_from_wire_id(info.flavor, h.model_family));
            info.tokenizer_kind_raw  = h.tokenizer_kind;
            info.tokenizer           = std::string(tokenizer_id(info.flavor, h.tokenizer_kind));
            info.wired_data_offset   = h.data_offset;
            info.wired_data_bytes    = h.data_bytes;
            info.unwired_data_offset = h.unwired_data_offset;
            info.unwired_data_bytes  = h.unwired_data_bytes;
            break;
        }

        default:
            return Status::Err(ErrorCode::Unsupported,
                               "decode_bundle_header: unsupported format_version " +
                                   std::to_string(h.format_version));
    }

    *out = std::move(info);
    return Status::Ok();
}

Status decode_bundle_header_bytes(std::span<const uint8_t> bytes, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "decode_bundle_header_bytes: null out");
    }
    if (bytes.size() < sizeof(BundleHeader)) {
        return Status::Err(ErrorCode::FormatError,
                           "decode_bundle_header_bytes: truncated header (" + std::to_string(bytes.size()) +
                               " < 4096 bytes)");
    }
    BundleHeader h;
    std::memcpy(&h, bytes.data(), sizeof(h));
    return decode_bundle_header(h, out);
}

Status validate_bundle_layout(const BundleHeader& h) {
    BundleInfo info;
    Status     st = decode_bundle_header(h, &info);
    if (!st.ok()) return st;

    // 4096 * 2^32 cannot overflow u64: num_tensors is u32.
    if (h.table_bytes != static_cast<uint64_t>(h.num_tensors) * kTensorDescBytes) {
        return layout_error("table_bytes != num_tensors * 256");
    }
    if (h.json_meta_bytes > kMaxJsonMetaBytes) {
        return layout_error("json_meta_bytes exceeds the " + std::to_string(kMaxJsonMetaBytes) + "-byte cap");
    }
    const bool has_table = h.table_bytes != 0;
    const bool has_json  = h.json_meta_bytes != 0;
    if (has_table) {
        if (h.table_offset < kHeaderBytes) return layout_error("tensor table overlaps the header");
        if (!range_within(h.table_offset, h.table_bytes, h.total_file_bytes)) {
            return layout_error("tensor table out of file bounds");
        }
        if (h.table_offset + h.table_bytes > h.data_offset) return layout_error("tensor table overlaps the data slab");
    }
    if (has_json) {
        if (h.json_meta_offset < kHeaderBytes) return layout_error("json metadata overlaps the header");
        if (!range_within(h.json_meta_offset, h.json_meta_bytes, h.total_file_bytes)) {
            return layout_error("json metadata out of file bounds");
        }
        if (h.json_meta_offset + h.json_meta_bytes > h.data_offset) return layout_error("json metadata overlaps the data slab");
    }
    if (has_table && has_json) {
        const bool disjoint = h.table_offset + h.table_bytes <= h.json_meta_offset ||
                              h.json_meta_offset + h.json_meta_bytes <= h.table_offset;
        if (!disjoint) return layout_error("tensor table and json metadata overlap");
    }
    return Status::Ok();
}

Status validate_tensor_desc(const BundleTensorDesc& d, const BundleInfo& info) {
    size_t name_len = 0;
    while (name_len < kNameMax && d.name[name_len] != '\0') ++name_len;
    if (name_len == 0) return desc_error("empty tensor name");
    if (name_len == kNameMax) return desc_error("tensor name is not NUL-terminated");
    if (d.ndim < 1 || d.ndim > 4) return desc_error("ndim must be 1..4");
    for (size_t i = d.ndim; i < 4; ++i) {
        if (d.shape[i] != 0) return desc_error("unused shape dimension is non-zero");
    }

    const bool unwired = info.format_version == kFormatVersionV2 && (d.tensor_flags & kTensorUnwired) != 0;
    const uint64_t slab = unwired ? info.unwired_data_bytes : info.wired_data_bytes;
    if ((d.data_offset % kTensorAlign) != 0) return desc_error("data_offset is not 128 B aligned");
    if (!range_within(d.data_offset, d.byte_length, slab)) return desc_error("data range exceeds its slab");
    if (d.aux_bytes != 0 && !range_within(d.aux_offset, d.aux_bytes, slab)) {
        return desc_error("aux range exceeds its slab");
    }
    if (info.format_version == kFormatVersionV2 && d.aux_bytes != 0 && (d.aux_offset % kTensorAlign) != 0) {
        return desc_error("aux_offset is not 128 B aligned");
    }
    return Status::Ok();
}

DynamoQMeta dynamoq_meta(const BundleTensorDesc& d) noexcept {
    DynamoQMeta m{};
    std::memcpy(&m, d.reserved, sizeof(m));
    return m;
}

FitqMeta fitq_meta(const BundleTensorDesc& d) noexcept {
    FitqMeta m{};
    std::memcpy(&m, d.reserved, sizeof(m));
    return m;
}

Status validate_fitq_meta(const BundleTensorDesc& d, uint32_t num_tensors) {
    const FitqMeta m = fitq_meta(d);
    if (m.magic != kFitqMetaMagic) return Status::Err(ErrorCode::FormatError, "validate_fitq_meta: bad magic");
    if (m.meta_version != 1) return Status::Err(ErrorCode::Unsupported, "validate_fitq_meta: unsupported meta_version");
    if (m.code == static_cast<uint8_t>(FitqCode::Unknown) || m.code > static_cast<uint8_t>(FitqCode::SignBits)) {
        return Status::Err(ErrorCode::FormatError, "validate_fitq_meta: invalid code");
    }
    if (m.reserved_u16 != 0 || !all_zero(m.reserved, sizeof(m.reserved))) {
        return Status::Err(ErrorCode::FormatError, "validate_fitq_meta: reserved bytes must be zero");
    }
    if (m.sign_tensor_index != 0xFFFFFFFFu && m.sign_tensor_index >= num_tensors) {
        return Status::Err(ErrorCode::FormatError, "validate_fitq_meta: sign_tensor_index out of range");
    }
    return Status::Ok();
}

} // namespace armature::format
