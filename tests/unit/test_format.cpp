// tests/unit/test_format.cpp — Unit tests for armature_format: frozen bundle headers (STATOR01/DYNAMO01 v1+v2),
// FITQ container metadata, safetensors metadata, and their bounds / truncation / unknown-dtype guards.

#include "armature/format.hpp"

#include "../format_fixtures.hpp"
#include "../test_check.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace armature;
using namespace armature::format;
using namespace armature::testfmt;

namespace {

constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();

std::span<const uint8_t> sp(const std::vector<uint8_t>& v) { return {v.data(), v.size()}; }

// ---------------------------------------------------------------------------------------------
// Frozen layouts (runtime mirror of the header's static_asserts + constants)
// ---------------------------------------------------------------------------------------------
void test_frozen_layout() {
    CHECK(sizeof(BundleHeader) == 4096);
    CHECK(sizeof(BundleTensorDesc) == 256);
    CHECK(sizeof(BundleModelDims) == 192);
    CHECK(sizeof(DynamoQMeta) == 40 && sizeof(FitqMeta) == 40);
    CHECK(sizeof(FitqPrefix) == 16 && sizeof(SafetensorsPrefix) == 8);
    CHECK(std::memcmp(kStatorMagic, "STATOR01", 8) == 0);
    CHECK(std::memcmp(kDynamoMagic, "DYNAMO01", 8) == 0);
    CHECK(kPageAlign == 16384 && kTensorAlign == 128);

    // Field bytes land at their documented offsets.
    BundleHeader h = make_header_v2();
    h.unwired_data_offset = 0x1122334455667788ULL;
    h.tokenizer_kind      = 0xAB;
    const auto b = header_bytes(h);
    CHECK(read_le64(b.data() + 344) == 0x1122334455667788ULL);
    CHECK(b[360] == 0xAB);
    CHECK(read_le32(b.data() + 8) == 2);
    CHECK(read_le32(b.data() + 12) == 4096);
    CHECK(read_le32(b.data() + 28) == 256);
    CHECK(read_le64(b.data() + 64) == 16384);
    CHECK(b[18] == 2 && b[19] == 0);  // model_family little-endian
}

// ---------------------------------------------------------------------------------------------
// Bundle header decode
// ---------------------------------------------------------------------------------------------
void test_decode_v1() {
    for (int flavor = 0; flavor < 2; ++flavor) {
        BundleHeader h = flavor == 0 ? make_header_v1(kDynamoMagic) : make_header_v1(kStatorMagic);
        h.weight_tier = 3;
        h.draft_tier  = 4;
        h.flags       = 0xF00D;
        for (int i = 0; i < 32; ++i) h.model_fp_blake3[i] = static_cast<uint8_t>(i + 1);

        BundleInfo info;
        info.path      = "/x/y.dynamo";
        info.json_meta = "{}";
        CHECK(decode_bundle_header(h, &info).ok());
        CHECK(info.flavor == (flavor == 0 ? BundleFlavor::Dynamo : BundleFlavor::Stator));
        CHECK(info.path == "/x/y.dynamo" && info.json_meta == "{}");  // caller-owned fields preserved
        CHECK(info.format_version == 1);
        CHECK(info.family == families::kInkling2 && info.family_wire == 1);
        CHECK(info.tokenizer == tokenizers::kTiktokenO200k);
        CHECK(info.weight_tier == 3 && info.draft_tier == 4 && info.flags == 0xF00D);
        CHECK(info.wired_data_offset == 16384 && info.wired_data_bytes == 16384);
        CHECK(info.unwired_data_offset == 0 && info.unwired_data_bytes == 0);
        CHECK(info.total_file_bytes == 32768);
        CHECK(info.model_fp[0] == 1 && info.model_fp[31] == 32);

        // v1 ignores bytes 18..19 and 344..4095 (never stricter than the original validator).
        h.model_family        = 0xFFFF;
        h.unwired_data_offset = 12345;  // misaligned garbage
        h.unwired_data_bytes  = kU64Max;
        h.tokenizer_kind      = 0xEE;
        h.v2_reserved[3]      = 9;
        h.padding[100]        = 7;
        BundleInfo again;
        CHECK(decode_bundle_header(h, &again).ok());
        CHECK(again.family == families::kInkling2 && again.unwired_data_bytes == 0);
    }
}

void test_decode_v2_and_identity_mapping() {
    BundleInfo info;
    BundleHeader h = make_header_v2(kStatorMagic, 3, 4);
    CHECK(decode_bundle_header(h, &info).ok());
    CHECK(info.flavor == BundleFlavor::Stator && info.format_version == 2);
    CHECK(info.family == families::kDeepSeekV41 && info.family_wire == 3);
    CHECK(info.unwired_data_offset == 32768 && info.unwired_data_bytes == 16384);

    // The TokenizerKind numbering DIFFERS per magic (pin the behavior).
    CHECK(tokenizer_id(BundleFlavor::Stator, 4) == tokenizers::kHfBpeDeepSeekV41);
    CHECK(tokenizer_id(BundleFlavor::Stator, 5) == tokenizers::kHfBpeMuseGlimmer);
    CHECK(tokenizer_id(BundleFlavor::Dynamo, 4) == tokenizers::kHfBpeMuseGlimmer);
    CHECK(tokenizer_id(BundleFlavor::Dynamo, 5).empty());
    for (BundleFlavor f : {BundleFlavor::Stator, BundleFlavor::Dynamo}) {
        CHECK(tokenizer_id(f, 0).empty());
        CHECK(tokenizer_id(f, 1) == tokenizers::kTiktokenO200k);
        CHECK(tokenizer_id(f, 2) == tokenizers::kTiktokenQwen4);
        CHECK(tokenizer_id(f, 3) == tokenizers::kHfBpeQwen4);
        CHECK(tokenizer_id(f, 200).empty());
    }
    BundleInfo di, si;
    // DYNAMO01 family 3 = muse_glimmer; STATOR01 family 4 = muse_glimmer (flavor-aware identity).
    CHECK(decode_bundle_header(make_header_v2(kDynamoMagic, 3, 4), &di).ok());
    CHECK(decode_bundle_header(make_header_v2(kStatorMagic, 4, 4), &si).ok());
    CHECK(di.tokenizer == tokenizers::kHfBpeMuseGlimmer && di.family == families::kMuseGlimmer && di.family_wire == 3);
    CHECK(si.tokenizer == tokenizers::kHfBpeDeepSeekV41 && si.family == families::kMuseGlimmer && si.family_wire == 4);
    BundleInfo dd, sd;
    CHECK(decode_bundle_header(make_header_v2(kDynamoMagic, 4, 4), &dd).ok() && dd.family.empty() && dd.family_wire == 4);
    CHECK(decode_bundle_header(make_header_v2(kStatorMagic, 3, 4), &sd).ok() && sd.family == families::kDeepSeekV41);

    // Family wire ids round-trip with armature::family_wire_id; unknown ids keep the raw value.
    for (uint16_t w = 1; w <= 5; ++w) {
        CHECK(family_wire_id(family_from_wire_id(w)) == w);
        CHECK(family_from_wire_id(w) == family_from_wire_id(BundleFlavor::Stator, w));  // 1-arg == Stator
        CHECK(family_wire_id(family_from_wire_id(BundleFlavor::Stator, w)) == w);
    }
    CHECK(family_from_wire_id(0).empty() && family_from_wire_id(6).empty());
    CHECK(family_from_wire_id(BundleFlavor::Stator, 1) == families::kInkling2);
    CHECK(family_from_wire_id(BundleFlavor::Stator, 2) == families::kQwen4);
    CHECK(family_from_wire_id(BundleFlavor::Stator, 3) == families::kDeepSeekV41);
    CHECK(family_from_wire_id(BundleFlavor::Stator, 4) == families::kMuseGlimmer);
    CHECK(family_from_wire_id(BundleFlavor::Stator, 5) == families::kNemoChonk);
    CHECK(family_from_wire_id(BundleFlavor::Dynamo, 1) == families::kInkling2);
    CHECK(family_from_wire_id(BundleFlavor::Dynamo, 2) == families::kQwen4);
    CHECK(family_from_wire_id(BundleFlavor::Dynamo, 3) == families::kMuseGlimmer);
    CHECK(family_from_wire_id(BundleFlavor::Dynamo, 4).empty() && family_from_wire_id(BundleFlavor::Dynamo, 5).empty());
    for (BundleFlavor f : {BundleFlavor::Stator, BundleFlavor::Dynamo}) {
        CHECK(family_from_wire_id(f, 0).empty() && family_from_wire_id(f, 6).empty() && family_from_wire_id(f, 0xFFFF).empty());
    }
    BundleInfo ext;
    CHECK(decode_bundle_header(make_header_v2(kDynamoMagic, 0x8123, 250), &ext).ok());
    CHECK(ext.family.empty() && ext.family_wire == 0x8123 && ext.tokenizer.empty() && ext.tokenizer_kind_raw == 250);
}

void test_decode_rejections() {
    BundleInfo out;
    out.path = "keep";
    auto expect_fail = [&](const BundleHeader& h, ErrorCode code) {
        BundleInfo o = out;
        Status     st = decode_bundle_header(h, &o);
        CHECK(!st.ok());
        CHECK(st.code == code);
        CHECK(o.format_version == 0);  // untouched on failure
    };
    CHECK(!decode_bundle_header(make_header_v1(), nullptr).ok());

    BundleHeader h = make_header_v1();
    h.magic[7] = '2';
    expect_fail(h, ErrorCode::FormatError);
    h = make_header_v1(); h.header_size = 4097;       expect_fail(h, ErrorCode::FormatError);
    h = make_header_v1(); h.tensor_desc_size = 255;   expect_fail(h, ErrorCode::FormatError);
    h = make_header_v1(); h.data_offset = 16385;      expect_fail(h, ErrorCode::FormatError);
    h = make_header_v1(); h.total_file_bytes = 32767; expect_fail(h, ErrorCode::FormatError);
    h = make_header_v1(); h.data_bytes = kU64Max;     expect_fail(h, ErrorCode::FormatError);  // wraparound
    h = make_header_v1(); h.data_offset = kU64Max - 16383; h.data_bytes = 16384; h.total_file_bytes = kU64Max;
    expect_fail(h, ErrorCode::FormatError);  // offset + bytes wraps to a small number
    h = make_header_v1(); h.format_version = 0;       expect_fail(h, ErrorCode::Unsupported);
    h = make_header_v1(); h.format_version = 3;       expect_fail(h, ErrorCode::Unsupported);
    h = make_header_v1(); h.format_version = 0xFFFFFFFFu; expect_fail(h, ErrorCode::Unsupported);

    h = make_header_v2(); h.model_family = 0;         expect_fail(h, ErrorCode::FormatError);
    h = make_header_v2(); h.tokenizer_kind = 0;       expect_fail(h, ErrorCode::FormatError);
    h = make_header_v2(); h.data_bytes = 16384 + 128; h.total_file_bytes = 60000; expect_fail(h, ErrorCode::FormatError);
    h = make_header_v2(); h.v2_reserved[6] = 1;       expect_fail(h, ErrorCode::FormatError);
    h = make_header_v2(); h.unwired_data_offset = 32768 + 1; expect_fail(h, ErrorCode::FormatError);
    h = make_header_v2(); h.unwired_data_bytes = 100; expect_fail(h, ErrorCode::FormatError);
    h = make_header_v2(); h.unwired_data_offset = 16384; expect_fail(h, ErrorCode::FormatError);  // overlaps wired
    h = make_header_v2(); h.total_file_bytes = 49151; expect_fail(h, ErrorCode::FormatError);      // unwired OOB
    h = make_header_v2(); h.unwired_data_offset = kU64Max & ~(kPageAlign - 1);
    expect_fail(h, ErrorCode::FormatError);                                                         // wraps
    h = make_header_v2(); h.unwired_data_bytes = 0;  expect_fail(h, ErrorCode::FormatError);        // offset != 0
    h = make_header_v2(); h.unwired_data_bytes = 0; h.unwired_data_offset = 0;
    BundleInfo ok_no_unwired;
    CHECK(decode_bundle_header(h, &ok_no_unwired).ok() && ok_no_unwired.unwired_data_bytes == 0);
}

void test_decode_bytes_truncation() {
    const auto good = header_bytes(make_header_v2());
    BundleInfo info;
    CHECK(decode_bundle_header_bytes(sp(good), &info).ok());
    for (size_t len = 0; len < good.size(); ++len) {
        BundleInfo o;
        CHECK(!decode_bundle_header_bytes({good.data(), len}, &o).ok());
    }
    CHECK(!decode_bundle_header_bytes(sp(good), nullptr).ok());
    // Extra trailing bytes are fine (only the first 4096 are the header).
    auto longer = good;
    longer.resize(8192, 0x5A);
    CHECK(decode_bundle_header_bytes(sp(longer), &info).ok());
}

void test_layout_and_desc_validators() {
    BundleHeader h = make_header_v1();
    h.num_tensors      = 2;
    h.table_offset     = 4096;
    h.table_bytes      = 512;
    h.json_meta_offset = 4096 + 512;
    h.json_meta_bytes  = 100;
    CHECK(validate_bundle_layout(h).ok());

    BundleHeader b = h; b.table_bytes = 511;               CHECK(!validate_bundle_layout(b).ok());
    b = h; b.table_offset = 4000;                          CHECK(!validate_bundle_layout(b).ok());   // inside header
    b = h; b.json_meta_offset = 4096 + 100;                CHECK(!validate_bundle_layout(b).ok());   // overlaps table
    b = h; b.json_meta_offset = 16384 - 50;                CHECK(!validate_bundle_layout(b).ok());   // runs into data
    b = h; b.json_meta_bytes = kMaxJsonMetaBytes + 1;      CHECK(!validate_bundle_layout(b).ok());
    b = h; b.json_meta_bytes = kU64Max;                    CHECK(!validate_bundle_layout(b).ok());
    b = h; b.table_offset = kU64Max - 100;                 CHECK(!validate_bundle_layout(b).ok());   // wrap
    b = h; b.magic[0] = 'X';                               CHECK(!validate_bundle_layout(b).ok());
    b = h; b.num_tensors = 0; b.table_bytes = 0; b.json_meta_bytes = 0;
    CHECK(validate_bundle_layout(b).ok());

    BundleInfo info;
    CHECK(decode_bundle_header(make_header_v2(), &info).ok());
    CHECK(validate_tensor_desc(make_desc("a.weight", 0, 16384), info).ok());
    CHECK(!validate_tensor_desc(make_desc("a", 64, 16384), info).ok());          // misaligned + OOB
    CHECK(!validate_tensor_desc(make_desc("a", 0, 16385), info).ok());           // OOB
    CHECK(!validate_tensor_desc(make_desc("a", kU64Max - 63, 128), info).ok());  // wrap
    CHECK(!validate_tensor_desc(make_desc("", 0, 128), info).ok());              // empty name
    BundleTensorDesc d = make_desc("n", 0, 128);
    d.ndim = 0;                       CHECK(!validate_tensor_desc(d, info).ok());
    d.ndim = 5;                       CHECK(!validate_tensor_desc(d, info).ok());
    d.ndim = 1; d.shape[2] = 1;       CHECK(!validate_tensor_desc(d, info).ok());   // unused dim non-zero
    d = make_desc("n", 0, 128);
    std::memset(d.name, 'x', sizeof(d.name));                                      // no NUL terminator
    CHECK(!validate_tensor_desc(d, info).ok());
    d = make_desc("u", 0, 16384); d.tensor_flags = kTensorUnwired;                 // unwired slab is 16 KiB
    CHECK(validate_tensor_desc(d, info).ok());
    d.byte_length = 16385;            CHECK(!validate_tensor_desc(d, info).ok());
    d = make_desc("aux", 0, 128); d.aux_offset = 16384; d.aux_bytes = 128;
    CHECK(!validate_tensor_desc(d, info).ok());                                    // aux OOB
    // v2: aux_offset must be 128 B aligned when aux_bytes != 0 (v1 stays lenient).
    d = make_desc("aux", 0, 128); d.aux_offset = 64; d.aux_bytes = 64;
    CHECK(!validate_tensor_desc(d, info).ok());
    d.aux_offset = 128;
    CHECK(validate_tensor_desc(d, info).ok());
    d.aux_offset = 64; d.aux_bytes = 0;                                            // no aux => offset ignored
    CHECK(validate_tensor_desc(d, info).ok());
    // v1 ignores tensor_flags (unwired bit selects nothing): wired slab only.
    BundleInfo v1;
    CHECK(decode_bundle_header(make_header_v1(), &v1).ok());
    d = make_desc("u", 0, 16384); d.tensor_flags = kTensorUnwired;
    CHECK(validate_tensor_desc(d, v1).ok());
}

void test_overlays() {
    BundleTensorDesc d = make_desc("t", 0, 128);
    FitqMeta fm{};
    fm.magic = kFitqMetaMagic; fm.meta_version = 1; fm.code = static_cast<uint8_t>(FitqCode::T3);
    fm.rot_in = 2048; fm.rot_out = 128; fm.unit = 0.25f; fm.sign_tensor_index = 0xFFFFFFFFu;
    std::memcpy(d.reserved, &fm, sizeof(fm));
    CHECK(validate_fitq_meta(d, 4).ok());
    const FitqMeta rt = fitq_meta(d);
    CHECK(rt.rot_in == 2048 && rt.rot_out == 128 && rt.unit == 0.25f);

    FitqMeta bad = fm; bad.magic = 0;                      std::memcpy(d.reserved, &bad, 40); CHECK(!validate_fitq_meta(d, 4).ok());
    bad = fm; bad.meta_version = 2;                        std::memcpy(d.reserved, &bad, 40); CHECK(!validate_fitq_meta(d, 4).ok());
    bad = fm; bad.code = 0;                                std::memcpy(d.reserved, &bad, 40); CHECK(!validate_fitq_meta(d, 4).ok());
    bad = fm; bad.code = 99;                               std::memcpy(d.reserved, &bad, 40); CHECK(!validate_fitq_meta(d, 4).ok());
    bad = fm; bad.reserved_u16 = 1;                        std::memcpy(d.reserved, &bad, 40); CHECK(!validate_fitq_meta(d, 4).ok());
    bad = fm; bad.reserved[19] = 1;                        std::memcpy(d.reserved, &bad, 40); CHECK(!validate_fitq_meta(d, 4).ok());
    bad = fm; bad.sign_tensor_index = 4;                   std::memcpy(d.reserved, &bad, 40); CHECK(!validate_fitq_meta(d, 4).ok());
    bad = fm; bad.sign_tensor_index = 3;                   std::memcpy(d.reserved, &bad, 40); CHECK(validate_fitq_meta(d, 4).ok());

    DynamoQMeta dq{};
    dq.magic = kDynamoQMetaMagic; dq.bits = 4; dq.sign_seed = 0x0102030405060708ULL; dq.act_group_id = 77;
    std::memcpy(d.reserved, &dq, sizeof(dq));
    const DynamoQMeta rdq = dynamoq_meta(d);
    CHECK(rdq.magic == kDynamoQMetaMagic && rdq.bits == 4 && rdq.sign_seed == 0x0102030405060708ULL &&
          rdq.act_group_id == 77);
}

// ---------------------------------------------------------------------------------------------
// FITQ
// ---------------------------------------------------------------------------------------------
void test_fitq_roundtrip() {
    FitqBuilder b    = make_fitq_all_kinds();
    const auto  file = b.build();
    FitqInfo    info;
    Status      st = parse_fitq(sp(file), file.size(), {}, &info);
    if (!st.ok()) std::fprintf(stderr, "parse_fitq: %s\n", st.message.c_str());
    CHECK(st.ok());
    CHECK(info.file_bytes == file.size() && info.data_start == 16 + info.header_bytes);
    CHECK(info.payload_end == b.max_end && info.data_start + info.payload_end == file.size());
    CHECK(info.records.size() == 5);
    CHECK(info.meta.weights_sha256 == hex64('c') && info.meta.signature == hex64('d'));
    CHECK(info.meta.names_head == "h" && info.meta.names_embedding == "emb");
    CHECK(!info.meta.partial && !info.meta.has_drafter);
    // Sorted by name; find() works.
    for (size_t i = 1; i < info.records.size(); ++i) CHECK(info.records[i - 1].name < info.records[i].name);
    const FitqRecord* emb = info.find("emb");
    CHECK(emb && emb->kind == FitqRecordKind::Exact && emb->code == FitqCode::Bf16 && emb->exact_elem_bytes == 2);
    CHECK(emb->shape.size() == 2 && emb->shape[0] == 4 && emb->role == "table" && emb->layer == -1);
    const FitqRecord* w = info.find("w");
    CHECK(w && w->kind == FitqRecordKind::Plain8 && w->rot_in == 16 && w->rot_out == 1 && w->sign_in == "sg");
    CHECK(w->primary >= 0 && w->parts[static_cast<size_t>(w->primary)].name == "u8");
    CHECK(w->parts[static_cast<size_t>(w->s_row)].nbytes == 32);
    const FitqRecord* p = info.find("p");
    CHECK(p && p->kind == FitqRecordKind::Packed && p->code == FitqCode::T2 && p->unit == 0.5f && !p->is_unknown);
    const FitqRecord* sg = info.find("sg");
    CHECK(sg && sg->kind == FitqRecordKind::Signs && sg->signs_n == 32 && sg->signs_block == 16);
    const FitqRecord* q = info.find("q");
    CHECK(q && q->kind == FitqRecordKind::Int8Row && q->rot_in == 0);
    CHECK(info.find("nope") == nullptr);
    for (const auto& r : info.records) {
        for (const auto& part : r.parts) CHECK(part.offset % 64 == 0);
    }

    // Extra bytes of payload beyond the header are not needed: header-only buffer works.
    const size_t hdr_only = static_cast<size_t>(info.data_start);
    FitqInfo     again;
    CHECK(parse_fitq({file.data(), hdr_only}, file.size(), {}, &again).ok());
    CHECK(again.records.size() == 5);
}

void test_fitq_prefix_guards() {
    FitqBuilder b    = make_fitq_all_kinds();
    auto        file = b.build();
    uint64_t    h    = 0;
    CHECK(parse_fitq_prefix(sp(file), file.size(), &h).ok() && h > 0 && (16 + h) % 64 == 0);
    CHECK(!parse_fitq_prefix(sp(file), file.size(), nullptr).ok());

    auto set_h = [&](std::vector<uint8_t> f, uint64_t v) {
        for (int i = 0; i < 8; ++i) f[8 + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFF);
        return f;
    };
    // Huge / corrupt header lengths are rejected before any allocation.
    for (uint64_t bad_h : {uint64_t{0}, uint64_t{1}, kFitqMaxHeaderBytes + 48, kFitqMaxHeaderBytes + 64,
                           uint64_t{file.size()} + 64, kU64Max, kU64Max - 15, kU64Max - 63,
                           uint64_t{1} << 63, uint64_t{1} << 40}) {
        auto f = set_h(file, bad_h);
        CHECK(!parse_fitq_prefix(sp(f), f.size(), &h).ok());
        FitqInfo info;
        CHECK(!parse_fitq(sp(f), f.size(), {}, &info).ok());
    }
    // Header length that is aligned and fits the file but whose JSON is not minimal-padded.
    {
        FitqInfo info;
        std::string padded = b.header_text();
        while (((16 + padded.size()) % 64) != 0) padded.push_back(' ');
        padded.append(64, ' ');  // pad == 64 or more => not minimal
        std::vector<uint8_t> f2 = {'F', 'I', 'T', 'Q', 1, 0, 0, 0};
        put_le64(&f2, padded.size());
        f2.insert(f2.end(), padded.begin(), padded.end());
        f2.resize(f2.size() + static_cast<size_t>(b.max_end), 0);
        CHECK(!parse_fitq(sp(f2), f2.size(), {}, &info).ok());
    }
    auto bad_magic = file; bad_magic[0] = 'X';
    CHECK(!parse_fitq_prefix(sp(bad_magic), bad_magic.size(), &h).ok());
    auto bad_ver = file; bad_ver[4] = 2;
    CHECK(!parse_fitq_prefix(sp(bad_ver), bad_ver.size(), &h).ok());
    CHECK(!parse_fitq_prefix({file.data(), 15}, file.size(), &h).ok());    // short buffer
    CHECK(!parse_fitq_prefix(sp(file), 63, &h).ok());                      // tiny file
    // Every truncation of the real file image (the file really ends early) is rejected.
    for (size_t len = 0; len < file.size(); ++len) {
        FitqInfo info;
        CHECK(!parse_fitq({file.data(), len}, len, {}, &info).ok());
    }
    // Real file size, but the caller only supplies a partial buffer: error, never over-read.
    for (size_t len = 0; len < 16 + h; ++len) {
        FitqInfo info;
        CHECK(!parse_fitq({file.data(), len}, file.size(), {}, &info).ok());
    }
}

void test_fitq_semantic_rejections() {
    auto expect_bad = [&](FitqBuilder& b, const std::string& text = "") {
        const auto f = text.empty() ? b.build() : b.build(text);
        FitqInfo   info;
        CHECK(!parse_fitq(sp(f), f.size(), {}, &info).ok());
    };
    // Wrong part size.
    { FitqBuilder b; b.add("e", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[4,8],\"dtype\":\"BF16\"", {{"data", 63}}); expect_bad(b); }
    // Misaligned part offset.
    { FitqBuilder b = make_fitq_all_kinds();
      std::string t = b.header_text();
      const size_t pos = t.find("\"data\":[0,64]");
      CHECK(pos != std::string::npos);
      t.replace(pos, 13, "\"data\":[1,64]");
      expect_bad(b, t); }
    // Part span offset overflow.
    { FitqBuilder b = make_fitq_all_kinds();
      std::string t = b.header_text();
      const size_t pos = t.find("\"data\":[0,64]");
      t.replace(pos, 13, "\"data\":[18446744073709551552,64]");
      expect_bad(b, t); }
    // Zero-length part.
    { FitqBuilder b; b.add("e", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[0],\"dtype\":\"U8\"", {{"data", 0}}); expect_bad(b); }
    // Shape overflow in exact.
    { FitqBuilder b; b.add("e", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[4294967296,4294967296],\"dtype\":\"U8\"", {{"data", 64}}); expect_bad(b); }
    // Missing tensor_sha256 entry (key count mismatch).
    { FitqBuilder b = make_fitq_all_kinds(); b.names.pop_back(); b.names.push_back("zzz"); expect_bad(b); }
    // Wrong format / version strings.
    { FitqBuilder b = make_fitq_all_kinds(); std::string t = b.header_text();
      t.replace(t.find("\"FITQ\""), 6, "\"FITR\""); expect_bad(b, t); }
    { FitqBuilder b = make_fitq_all_kinds(); std::string t = b.header_text();
      t.replace(t.find("\"version\":1"), 11, "\"version\":2"); expect_bad(b, t); }
    // Non-printable byte in header.
    { FitqBuilder b = make_fitq_all_kinds(); std::string t = b.header_text(); t[5] = '\t'; expect_bad(b, t); }
    // Not JSON / not an object.
    { FitqBuilder b = make_fitq_all_kinds(); expect_bad(b, "[1,2,3]"); expect_bad(b, "{\"format\":"); }
    // Payload size mismatch with the header (trailing garbage or missing payload).
    { FitqBuilder b = make_fitq_all_kinds(); auto f = b.build(); f.push_back(0); FitqInfo i; CHECK(!parse_fitq(sp(f), f.size(), {}, &i).ok()); }
    { FitqBuilder b = make_fitq_all_kinds(); auto f = b.build(); f.pop_back(); FitqInfo i; CHECK(!parse_fitq(sp(f), f.size(), {}, &i).ok()); }
    // sign_in naming a missing / wrong-shaped signs record.
    { FitqBuilder b = make_fitq_all_kinds(); std::string t = b.header_text();
      t.replace(t.find("\"sign_in\":\"sg\""), 14, "\"sign_in\":\"xx\""); expect_bad(b, t); }
    // Duplicate keys inside a record / duplicate tensor names.
    { FitqBuilder b; b.add("e", "\"kind\":\"exact\",\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[2],\"dtype\":\"U8\"", {{"data", 2}}); expect_bad(b); }
    { FitqBuilder b; b.add("e", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[2],\"dtype\":\"U8\"", {{"data", 2}});
      b.add("e", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[2],\"dtype\":\"U8\"", {{"data", 2}}); expect_bad(b); }
    // Overlapping parts rejected by default, tolerated with allow_overlap.
    {
        FitqInfo    i;
        FitqBuilder b2;
        b2.add("a", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[64],\"dtype\":\"U8\"", {{"data", 64}});
        b2.add("b", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[64],\"dtype\":\"U8\"", {{"data", 64}});
        std::string t2 = b2.header_text();
        t2.replace(t2.rfind("\"data\":[64,64]"), 14, "\"data\":[0,64] ");
        b2.max_end = 64;
        const auto f2 = b2.build(t2);
        CHECK(!parse_fitq(sp(f2), f2.size(), {}, &i).ok());
        FitqParseOptions o;
        o.allow_overlap = true;
        CHECK(parse_fitq(sp(f2), f2.size(), o, &i).ok());
    }
    // Duplicate keys in container objects (meta.source_files / meta.drafter / drafter.target): each control
    // without the duplicate is accepted, the duplicated variant is rejected.
    {
        FitqBuilder b = make_fitq_all_kinds();
        FitqInfo    i;
        const std::string sf   = "\"a.bin\":{\"bytes\":1,\"sha256\":\"" + hex64('e') + "\"}";
        const std::string tgt  = "{\"model_type\":\"m\",\"config_sha256\":\"" + hex64('f') + "\"}";
        auto accepts = [&](const std::string& extra) {
            const auto f = b.build(b.header_text(extra));
            return parse_fitq(sp(f), f.size(), {}, &i).ok();
        };
        CHECK(accepts(",\"source_files\":{" + sf + "}"));
        {
            FitqBuilder sb = make_fitq_all_kinds();
            const auto  sfile = sb.build(sb.header_text(",\"source_files\":{\"a.json\":{\"bytes\":42,\"sha256\":\"" + hex64('e') +
                                                        "\"},\"b.bin\":{\"bytes\":7,\"sha256\":\"" + hex64('f') + "\"}}"));
            FitqInfo    si;
            CHECK(parse_fitq(sp(sfile), sfile.size(), {}, &si).ok());
            const auto& se = si.meta.source_file_entries;
            CHECK(si.meta.source_files.size() == 2 && se.size() == 2);
            for (size_t k = 0; k < se.size(); ++k) CHECK(se[k].name == si.meta.source_files[k]);
            CHECK(se[0].name == "a.json" && se[0].bytes == 42 && se[0].sha256 == hex64('e'));
            CHECK(se[1].name == "b.bin" && se[1].bytes == 7 && se[1].sha256 == hex64('f'));
        }
        CHECK(!accepts(",\"source_files\":{" + sf + "," + sf + "}"));
        CHECK(accepts(",\"drafter\":{\"target\":" + tgt + ",\"linear\":\"x\"}"));
        CHECK(!accepts(",\"drafter\":{\"target\":" + tgt + ",\"linear\":\"x\",\"linear\":\"y\"}"));
        const std::string tgt_dup = "{\"model_type\":\"m\",\"model_type\":\"m\",\"config_sha256\":\"" + hex64('f') + "\"}";
        CHECK(!accepts(",\"drafter\":{\"target\":" + tgt_dup + "}"));
        // Duplicate meta key (e.g. two "snapshot" entries) and duplicate tensors key.
        CHECK(!accepts(",\"snapshot\":\"a\",\"snapshot\":\"b\""));
        CHECK(accepts(",\"snapshot\":\"a\""));
        // Duplicate record name in `tensors` paired with a same-size tensor_sha256 map.
        FitqBuilder d;
        d.add("e", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[2],\"dtype\":\"U8\"", {{"data", 2}});
        d.add("e", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[2],\"dtype\":\"U8\"", {{"data", 2}});
        const auto df = d.build();
        CHECK(!parse_fitq(sp(df), df.size(), {}, &i).ok());
    }
    // meta.partial rejected unless allowed; sizes/stats forbidden.
    {
        FitqBuilder b = make_fitq_all_kinds();
        const auto  f = b.build(b.header_text(",\"partial\":{\"done\":1}"));
        FitqInfo    i;
        CHECK(!parse_fitq(sp(f), f.size(), {}, &i).ok());
        FitqParseOptions o;
        o.allow_partial = true;
        CHECK(parse_fitq(sp(f), f.size(), o, &i).ok() && i.meta.partial);
        const auto g = b.build(b.header_text(",\"stats\":{}"));
        CHECK(!parse_fitq(sp(g), g.size(), o, &i).ok());
    }
}

void test_fitq_packed_size_overflow() {
    // Regression: tiles = (n/16)*(k/16) wraps u64 (n = k = 16 * (2^32 + 1) => 2^33 + 1 tiles), making a tiny
    // claimed `streams` part look consistent. Header-only image: no payload is ever allocated.
    const uint64_t n       = 16ULL * ((1ULL << 32) + 1);
    const uint64_t wrapped = ((1ULL << 33) + 1) * 64;  // (wrapped tiles) * W(16) * 4
    FitqBuilder    b;
    b.add_packed_t2("big", n, n, wrapped, 2 * n);
    uint64_t   file_bytes = 0;
    const auto img        = b.build_header_only(&file_bytes);
    FitqInfo   info;
    CHECK(!parse_fitq(sp(img), file_bytes, {}, &info).ok());

    // Sanity: a legitimately large, consistent record is accepted from a header-only image.
    FitqBuilder ok;
    ok.add_packed_t2("big", 16 * 1024, 16 * 1024, 1024ULL * 1024 * 64, 2 * 16 * 1024);
    const auto img2 = ok.build_header_only(&file_bytes);
    CHECK(parse_fitq(sp(img2), file_bytes, {}, &info).ok());
}

void test_fitq_forward_compat_unknowns() {
    // Unknown kind / unknown exact dtype / unknown code / extra key => `is_unknown` (skipped), not a failure.
    FitqBuilder b;
    b.add("k", "\"kind\":\"packedrow\",\"layer\":0,\"role\":\"r\",\"shape\":[16,16]", {{"streams", 64}});
    b.add("d", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[4],\"dtype\":\"F4_E2M1\"", {{"data", 3}});
    b.add("c", "\"kind\":\"packed\",\"layer\":0,\"role\":\"r\",\"shape\":[16,16],\"code\":\"t9\"", {{"streams", 64}});
    b.add("x", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[4],\"dtype\":\"U8\",\"future\":1", {{"data", 4}});
    b.add("p", "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[4],\"dtype\":\"U8\"", {{"data", 4}, {"extra", 4}});
    const auto f = b.build();
    FitqInfo   info;
    Status     st = parse_fitq(sp(f), f.size(), {}, &info);
    if (!st.ok()) std::fprintf(stderr, "forward-compat: %s\n", st.message.c_str());
    CHECK(st.ok());
    for (const char* n : {"k", "d", "c", "x", "p"}) {
        const FitqRecord* r = info.find(n);
        CHECK(r && r->is_unknown && r->kind == FitqRecordKind::Unknown && !r->unknown_reason.empty());
    }
    CHECK(info.find("d")->unknown_reason.find("F4_E2M1") != std::string::npos);
}

// ---------------------------------------------------------------------------------------------
// safetensors
// ---------------------------------------------------------------------------------------------
void test_safetensors_roundtrip() {
    const std::vector<StSpec> specs = {
        {"model.embed.weight", "BF16", {8, 4}},
        {"model.norm.weight", "F32", {4}},
        {"scalar", "U8", {}},
        {"empty", "F16", {0, 3}},
        {"q.I64", "I64", {2}},
        {"fp8", "F8_E4M3", {16}},
    };
    uint64_t   data_bytes = 0;
    const auto file = build_safetensors(specs, {{"format", "pt"}, {"note", "hi"}}, &data_bytes);
    SafetensorsInfo info;
    Status          st = parse_safetensors(sp(file), file.size(), &info);
    if (!st.ok()) std::fprintf(stderr, "parse_safetensors: %s\n", st.message.c_str());
    CHECK(st.ok());
    CHECK(info.tensors.size() == specs.size());
    CHECK(info.file_bytes == file.size() && info.data_offset == info.header_bytes + 8);
    CHECK(info.metadata.size() == 2 && info.metadata[0].first == "format" && info.metadata[1].second == "hi");
    const SafetensorsTensorInfo* e = info.find("model.embed.weight");
    CHECK(e && e->dtype == SafetensorsDType::BF16 && e->shape == std::vector<uint64_t>({8, 4}) && e->nbytes() == 64);
    CHECK(e->file_offset == info.data_offset + e->data_begin);
    const SafetensorsTensorInfo* s = info.find("scalar");
    CHECK(s && s->shape.empty() && s->nbytes() == 1);
    CHECK(info.find("empty") && info.find("empty")->nbytes() == 0);
    CHECK(info.find("missing") == nullptr);
    uint64_t sum = 0;
    for (const auto& t : info.tensors) sum += t.nbytes();
    CHECK(sum == data_bytes);
    for (size_t i = 1; i < info.tensors.size(); ++i) CHECK(info.tensors[i - 1].data_begin <= info.tensors[i].data_begin);

    // Empty header object is valid; "{}" header with zero data.
    const auto empty = raw_safetensors("{}", 0);
    CHECK(parse_safetensors(sp(empty), empty.size(), &info).ok() && info.tensors.empty());
}

void test_safetensors_dtype_table() {
    const std::pair<const char*, size_t> all[] = {
        {"BOOL", 1}, {"U8", 1}, {"I8", 1}, {"U16", 2}, {"I16", 2}, {"U32", 4}, {"I32", 4}, {"U64", 8}, {"I64", 8},
        {"F16", 2}, {"BF16", 2}, {"F32", 4}, {"F64", 8}, {"F8_E4M3", 1}, {"F8_E5M2", 1}};
    for (const auto& [n, sz] : all) {
        const SafetensorsDType dt = parse_safetensors_dtype(n);
        CHECK(dt != SafetensorsDType::Unknown);
        CHECK(safetensors_dtype_name(dt) == n && safetensors_dtype_size(dt) == sz);
        const auto f = build_safetensors({{"t", n, {3, 5}}});
        SafetensorsInfo info;
        CHECK(parse_safetensors(sp(f), f.size(), &info).ok());
        CHECK(info.tensors[0].nbytes() == 15 * sz);
    }
    for (const char* bad : {"", "f32", "F32 ", "BF8", "FP8", "F4", "I128", "U128", "float32", "F8_E4M3FN", "bool", "STR"}) {
        CHECK(parse_safetensors_dtype(bad) == SafetensorsDType::Unknown);
        const auto f = raw_safetensors(std::string("{\"t\":{\"dtype\":\"") + bad + "\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1);
        SafetensorsInfo info;
        CHECK(!parse_safetensors(sp(f), f.size(), &info).ok());
    }
    CHECK(safetensors_dtype_size(SafetensorsDType::Unknown) == 0 && safetensors_dtype_name(SafetensorsDType::Unknown).empty());
}

void test_safetensors_prefix_guards() {
    uint64_t n = 0;
    std::vector<uint8_t> p;
    // Huge/corrupt N with no header bytes present: rejected, no allocation, no exception.
    for (uint64_t bad : {uint64_t{0}, kSafetensorsMaxHeaderBytes + 1, uint64_t{1} << 32, uint64_t{1} << 62, uint64_t{1} << 63,
                         kU64Max, kU64Max - 7, kU64Max - 8}) {
        p.clear();
        put_le64(&p, bad);
        for (uint64_t file_bytes : {uint64_t{8}, uint64_t{16}, uint64_t{4096}, kU64Max}) {
            CHECK(!parse_safetensors_prefix(sp(p), file_bytes, &n).ok());
            SafetensorsInfo info;
            CHECK(!parse_safetensors(sp(p), file_bytes, &info).ok());
        }
    }
    // N within the cap but larger than the real file.
    p.clear(); put_le64(&p, 1000);
    CHECK(!parse_safetensors_prefix(sp(p), 500, &n).ok());
    CHECK(!parse_safetensors_prefix(sp(p), 1007, &n).ok());   // N > file - 8
    CHECK(parse_safetensors_prefix(sp(p), 1008, &n).ok() && n == 1000);
    CHECK(parse_safetensors_prefix(sp(p), kU64Max, &n).ok());
    // N == cap exactly is allowed by the prefix check.
    p.clear(); put_le64(&p, kSafetensorsMaxHeaderBytes);
    CHECK(parse_safetensors_prefix(sp(p), 8 + kSafetensorsMaxHeaderBytes, &n).ok());
    // Prefix passes but the buffer lacks the header bytes: error (InvalidArgument), never over-read.
    SafetensorsInfo info;
    Status st = parse_safetensors(sp(p), 8 + kSafetensorsMaxHeaderBytes, &info);
    CHECK(!st.ok() && st.code == ErrorCode::InvalidArgument);
    CHECK(!parse_safetensors_prefix({p.data(), 7}, 4096, &n).ok());
    CHECK(!parse_safetensors_prefix(sp(p), 7, &n).ok());
    CHECK(!parse_safetensors_prefix(sp(p), 4096, nullptr).ok());
    CHECK(!parse_safetensors(sp(p), 4096, nullptr).ok());
}

void test_safetensors_truncation() {
    const auto file = build_safetensors({{"a", "F32", {3, 3}}, {"b", "U8", {10}}}, {{"k", "v"}});
    SafetensorsInfo info;
    CHECK(parse_safetensors(sp(file), file.size(), &info).ok());
    for (size_t len = 0; len < file.size(); ++len) {
        // The file really ends at `len`.
        CHECK(!parse_safetensors({file.data(), len}, len, &info).ok());
        // The caller supplied only `len` bytes of a longer file (e.g. a header-only pread).
        if (len < 8 + info.header_bytes) CHECK(!parse_safetensors({file.data(), len}, file.size(), &info).ok());
    }
    // Header-only buffer with the true file size succeeds (data section need not be present).
    CHECK(parse_safetensors({file.data(), static_cast<size_t>(8 + info.header_bytes)}, file.size(), &info).ok());
}

void test_safetensors_semantic_rejections() {
    auto bad = [&](const std::string& json, uint64_t data_bytes) {
        const auto      f = raw_safetensors(json, data_bytes);
        SafetensorsInfo info;
        const Status    st = parse_safetensors(sp(f), f.size(), &info);
        if (st.ok()) std::fprintf(stderr, "unexpectedly accepted: %s\n", json.c_str());
        CHECK(!st.ok());
        CHECK(st.code == ErrorCode::FormatError);
    };
    auto T = [](const std::string& dtype, const std::string& shape, const std::string& offs) {
        return "\"t\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":" + offs + "}";
    };
    bad("not json", 0);
    bad("[]", 0);
    bad("{\"t\":5}", 0);
    bad("{" + T("F32", "[2]", "[0,8]") + "," + T("F32", "[2]", "[8,16]") + "}", 16);        // duplicate name
    bad("{" + T("F32", "[2]", "[0,8]") + ",\"__metadata__\":{\"a\":1}}", 8);                 // non-string metadata
    bad("{" + T("F32", "[2]", "[0,8]") + ",\"__metadata__\":[]}", 8);                        // metadata not object
    bad("{\"__metadata__\":{},\"__metadata__\":{}," + T("F32", "[2]", "[0,8]") + "}", 8);    // dup metadata
    bad("{" + T("F32", "[2]", "[8,0]") + "}", 8);                                            // end < begin
    bad("{" + T("F32", "[2]", "[0,8]") + "}", 7);                                            // beyond data section
    bad("{" + T("F32", "[2]", "[0,4]") + "}", 8);                                            // numel*esz mismatch
    bad("{" + T("F32", "[2]", "[0,12]") + "}", 12);
    bad("{" + T("F32", "[4294967296,4294967296,4]", "[0,0]") + "}", 0);                      // numel overflow
    bad("{" + T("F32", "[4611686018427387904]", "[0,0]") + "}", 0);                          // numel*esz overflow
    bad("{" + T("F32", "[-1]", "[0,4]") + "}", 4);                                           // negative dim
    bad("{" + T("F32", "[1.5]", "[0,4]") + "}", 4);                                          // float dim
    bad("{" + T("F32", "[1]", "[0,4,8]") + "}", 8);                                          // 3 offsets
    bad("{" + T("F32", "[1]", "[0]") + "}", 8);                                              // 1 offset
    bad("{" + T("F32", "[1]", "[-1,3]") + "}", 8);
    bad("{" + T("F32", "[1]", "[0,18446744073709551616]") + "}", 8);                         // > u64
    bad("{" + T("F32", "\"x\"", "[0,4]") + "}", 4);
    bad("{\"t\":{\"shape\":[1],\"data_offsets\":[0,4]}}", 4);                                // no dtype
    bad("{\"t\":{\"dtype\":3,\"shape\":[1],\"data_offsets\":[0,4]}}", 4);                    // dtype not string
    bad("{\"t\":{\"dtype\":\"F32\",\"data_offsets\":[0,4]}}", 4);                            // no shape
    bad("{\"t\":{\"dtype\":\"F32\",\"shape\":[1]}}", 4);                                     // no offsets
    bad("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
        "\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", 8);               // overlap
    // Valid: empty tensors may share an offset; metadata may be empty.
    {
        const auto      f = raw_safetensors("{\"a\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[4,4]},"
                                            "\"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},"
                                            "\"__metadata__\":{}}", 4);
        SafetensorsInfo info;
        CHECK(parse_safetensors(sp(f), f.size(), &info).ok() && info.tensors.size() == 2);
    }
    // Unicode escapes in names survive.
    {
        const auto f = raw_safetensors("{\"w\\u00e9\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1);
        SafetensorsInfo info;
        CHECK(parse_safetensors(sp(f), f.size(), &info).ok() && info.tensors[0].name == "w\xC3\xA9");
    }
}

// ---------------------------------------------------------------------------------------------
// Wave 3: magneto parity (PackedRow, record metadata, strict layout, deep duplicate keys, raw JSON spans)
// ---------------------------------------------------------------------------------------------
std::string trellis_json(const FitqCodeSpec& s) {
    char centre[48];
    std::snprintf(centre, sizeof centre, "%.8f", s.centre());  // centre256 / 256 has <= 8 decimals: exact
    return "\"code\":\"" + std::string(s.name) + "\",\"effort\":\"e\",\"unit\":0.5,\"centre\":" + centre +
           ",\"L\":" + std::to_string(s.L) + ",\"kS\":" + std::to_string(s.kS) + ",\"V\":4";
}

std::string packedrow_fields(const FitqCodeSpec& s, uint64_t r, uint64_t d) {
    return "\"kind\":\"packedrow\",\"layer\":3,\"role\":\"lut\",\"shape\":[" + std::to_string(r) + "," +
           std::to_string(d) + "]," + trellis_json(s);
}

std::string packed_fields(const FitqCodeSpec& s, uint64_t n, uint64_t k, uint64_t rot_in, uint64_t rot_out,
                          const std::string& sign_in) {
    return "\"kind\":\"packed\",\"layer\":0,\"role\":\"x\",\"shape\":[" + std::to_string(n) + "," + std::to_string(k) +
           "]," + trellis_json(s) + ",\"rot_in\":" + std::to_string(rot_in) + ",\"rot_out\":" +
           std::to_string(rot_out) + ",\"sign_in\":" + (sign_in.empty() ? "null" : "\"" + sign_in + "\"");
}

FitqParseOptions pr_opts() {  // the Wave 3 default for these helpers: packedrow recognized
    FitqParseOptions o;
    o.accept_packedrow = true;
    return o;
}

bool fitq_ok(const FitqBuilder& b, const std::string& text, const FitqParseOptions& o = pr_opts(), FitqInfo* out = nullptr) {
    const auto f = b.build(text);
    FitqInfo   tmp;
    return parse_fitq(sp(f), f.size(), o, out ? out : &tmp).ok();
}

void test_fitq_code_table_and_ring_words() {
    CHECK(kFitqCodeSpecs[0].W_c == 16 && !kFitqCodeSpecs[0].is_split());
    CHECK(kFitqCodeSpecs[3].is_q2 && kFitqCodeSpecs[3].kS_c == 6 && kFitqCodeSpecs[3].f_bits == 2 &&
          kFitqCodeSpecs[3].sc == 1 && kFitqCodeSpecs[3].delta == 4 && kFitqCodeSpecs[3].W_c == 12 &&
          kFitqCodeSpecs[3].W_f == 16);
    CHECK(kFitqCodeSpecs[4].kS_c == 8 && kFitqCodeSpecs[4].f_bits == 2 && !kFitqCodeSpecs[4].is_q2);
    CHECK(kFitqCodeSpecs[5].f_bits == 3 && kFitqCodeSpecs[5].sc == 4 && kFitqCodeSpecs[5].delta == 7 &&
          kFitqCodeSpecs[5].W_f == 24);
    CHECK(kFitqCodeSpecs[6].f_bits == 4 && kFitqCodeSpecs[6].sc == 4 && kFitqCodeSpecs[6].delta == 3 &&
          kFitqCodeSpecs[6].W_f == 32);
    CHECK(kFitqCodeSpecs[4].centre() == 7296.0 / 256.0);
    for (const auto& s : kFitqCodeSpecs) {
        CHECK(fitq_ring_words(s, 256) == s.W);
        CHECK(fitq_ring_words(s, 0) == 0 && fitq_ring_words(s, 33) == 0);
        CHECK(fitq_packedrow_stride_words(s, 0) == 0 && fitq_packedrow_stride_words(s, 48 + 1) == 0);
        CHECK(fitq_packedrow_stride_words(s, 256) == s.W && fitq_packedrow_stride_words(s, 512) == 2 * s.W);
        CHECK(fitq_packedrow_stride_words(s, 288) == s.W + fitq_ring_words(s, 32));
    }
    CHECK(fitq_ring_words(kFitqCodeSpecs[0], 64) == 4 && fitq_packedrow_stride_words(kFitqCodeSpecs[0], 288) == 18);
    CHECK(fitq_packedrow_stride_words(kFitqCodeSpecs[4], 288) == 36);
    CHECK(fitq_packedrow_stride_words(kFitqCodeSpecs[3], 288) == 32);
}

void test_fitq_packedrow() {
    for (const auto& s : kFitqCodeSpecs) {
        for (uint64_t d : {uint64_t{32}, uint64_t{64}, uint64_t{256}, uint64_t{288}, uint64_t{544}}) {
            const uint64_t r       = 3;
            const uint64_t streams = r * fitq_packedrow_stride_words(s, static_cast<uint32_t>(d)) * 4;
            FitqBuilder    b;
            b.add("lut", packedrow_fields(s, r, d), {{"scale", 2 * r}, {"streams", streams}});
            FitqInfo info;
            CHECK(fitq_ok(b, b.header_text(), pr_opts(), &info));
            // Without opt-in, packedrow stays a forward-compat unknown record (dynamo-compatible default).
            {
                FitqInfo legacy;
                CHECK(fitq_ok(b, b.header_text(), {}, &legacy));
                CHECK(legacy.records[0].is_unknown && legacy.records[0].kind == FitqRecordKind::Unknown &&
                      legacy.records[0].unknown_reason.find("packedrow") != std::string::npos);
            }
            const FitqRecord* rec = info.find("lut");
            CHECK(rec && rec->kind == FitqRecordKind::PackedRow && rec->code == s.code && !rec->is_unknown);
            CHECK(rec->shape.size() == 2 && rec->shape[0] == r && rec->shape[1] == d);
            CHECK(rec->unit == 0.5f && rec->effort == "e" && rec->centre == s.centre());
            CHECK(rec->L == s.L && rec->kS == s.kS && rec->V == 4 && rec->layer == 3 && rec->role == "lut");
            CHECK(rec->rot_in == 0 && rec->rot_out == 0 && !rec->has_sign_in);
            CHECK(rec->primary >= 0 && rec->parts[static_cast<size_t>(rec->primary)].name == "streams");
            CHECK(rec->s_row >= 0 && rec->parts[static_cast<size_t>(rec->s_row)].name == "scale");
            CHECK(rec->out_signs == -1);

            FitqBuilder bad_streams;
            bad_streams.add("lut", packedrow_fields(s, r, d), {{"scale", 2 * r}, {"streams", streams + 4}});
            CHECK(!fitq_ok(bad_streams, bad_streams.header_text()));
            FitqBuilder bad_scale;
            bad_scale.add("lut", packedrow_fields(s, r, d), {{"scale", 2 * r + 2}, {"streams", streams}});
            CHECK(!fitq_ok(bad_scale, bad_scale.header_text()));
            FitqBuilder missing;
            missing.add("lut", packedrow_fields(s, r, d), {{"streams", streams}});
            CHECK(!fitq_ok(missing, missing.header_text()));
        }
    }
    const FitqCodeSpec& t2 = kFitqCodeSpecs[0];
    auto reject = [&](const std::string& fields, uint64_t scale = 6, uint64_t streams = 48) {
        FitqBuilder b;
        b.add("lut", fields, {{"scale", scale}, {"streams", streams}});
        CHECK(!fitq_ok(b, b.header_text()));
    };
    auto unknown = [&](const std::string& fields, std::vector<std::pair<std::string, uint64_t>> parts) {
        FitqBuilder b;
        b.add("lut", fields, parts);
        FitqInfo i;
        CHECK(fitq_ok(b, b.header_text(), pr_opts(), &i));
        CHECK(i.records.size() == 1 && i.records[0].is_unknown && i.records[0].kind == FitqRecordKind::Unknown);
    };
    // Control: R=3, d=64, t2 -> stride 4 -> streams 48, scale 6.
    {
        FitqBuilder b;
        b.add("lut", packedrow_fields(t2, 3, 64), {{"scale", 6}, {"streams", 48}});
        CHECK(fitq_ok(b, b.header_text()));
    }
    reject(packedrow_fields(t2, 3, 48));  // d % 32 != 0
    reject(packedrow_fields(t2, 3, 0), 6, 64);
    reject(packedrow_fields(t2, 0, 64), 64, 64);
    reject("\"kind\":\"packedrow\",\"layer\":0,\"role\":\"x\",\"shape\":[3],"  + trellis_json(t2));
    reject("\"kind\":\"packedrow\",\"layer\":0,\"role\":\"x\",\"shape\":[3,64,1]," + trellis_json(t2));
    {
        std::string f = packedrow_fields(t2, 3, 64);
        auto        sub = [&](const std::string& from, const std::string& to) {
            std::string g = f;
            const auto  p = g.find(from);
            CHECK(p != std::string::npos);
            g.replace(p, from.size(), to);
            return g;
        };
        reject(sub("\"unit\":0.5", "\"unit\":1"));              // integer-typed unit
        reject(sub("\"unit\":0.5", "\"unit\":0.1"));            // not an exact fp32
        reject(sub("\"unit\":0.5", "\"unit\":-0.5"));
        reject(sub("\"centre\":126.35546875", "\"centre\":126.5"));
        reject(sub("\"L\":32", "\"L\":31"));
        reject(sub("\"kS\":8", "\"kS\":9"));
        reject(sub("\"V\":4", "\"V\":3"));
        reject(sub("\"effort\":\"e\",", ""));                    // missing effort
        reject(sub("\"effort\":\"e\"", "\"effort\":5"));
        reject(sub("\"code\":\"t2\"", "\"code\":5"));            // code not a string
        // Forward-compat: extra key / extra part / unknown code => unknown record, not an error.
        unknown(f + ",\"rot_in\":1", {{"scale", 6}, {"streams", 48}});
        unknown(f, {{"extra", 64}, {"scale", 6}, {"streams", 48}});
        unknown(sub("\"code\":\"t2\"", "\"code\":\"t9\""), {{"scale", 6}, {"streams", 48}});
    }
}

void test_fitq_record_metadata_fields() {
    const FitqBuilder b = make_fitq_all_kinds();
    const auto        f = b.build();
    FitqInfo          info;
    CHECK(parse_fitq(sp(f), f.size(), {}, &info).ok());
    const FitqRecord* p = info.find("p");
    CHECK(p && p->effort == "e" && p->centre == 32347.0 / 256.0 && p->L == 32 && p->kS == 8 && p->V == 4);
    CHECK(!p->has_sign_in && p->sign_in.empty());
    const FitqRecord* w = info.find("w");
    CHECK(w && w->has_sign_in && w->sign_in == "sg" && w->effort.empty() && w->L == 0 && w->kS == 0 && w->V == 0);
    CHECK(info.find("emb")->effort.empty() && info.find("q")->L == 0);
}

void test_fitq_enforce_engine_blocks() {
    const FitqCodeSpec& t2 = kFitqCodeSpecs[0];
    FitqParseOptions    eng;
    eng.enforce_engine_blocks = true;
    {   // rot_in = 8192 > 4096
        FitqBuilder b;
        b.add("sg", "\"kind\":\"signs\",\"layer\":-1,\"role\":\"x\",\"shape\":[8192],\"n\":8192,\"block\":8192", {{"bits", 1024}});
        b.add("w", packed_fields(t2, 16, 8192, 8192, 1, "sg"), {{"streams", 512 * 16 * 4}, {"s_row", 32}});
        CHECK(fitq_ok(b, b.header_text()));
        CHECK(!fitq_ok(b, b.header_text(), eng));
        CHECK(fitq_ok(b, b.header_text(), {}));
    }
    {   // rot_out = 256 > 128
        FitqBuilder b;
        b.add("w", packed_fields(t2, 256, 16, 1, 256, ""), {{"streams", 16 * 1 * 16 * 4}, {"s_row", 512}, {"out_signs", 32}});
        CHECK(fitq_ok(b, b.header_text()));
        CHECK(!fitq_ok(b, b.header_text(), eng));
    }
    {   // within limits stays accepted
        FitqBuilder b;
        b.add("sg", "\"kind\":\"signs\",\"layer\":-1,\"role\":\"x\",\"shape\":[4096],\"n\":4096,\"block\":4096", {{"bits", 512}});
        b.add("w", packed_fields(t2, 128, 4096, 4096, 128, "sg"),
              {{"streams", 8 * 256 * 16 * 4}, {"s_row", 256}, {"out_signs", 16}});
        CHECK(fitq_ok(b, b.header_text(), eng));
    }
}

void test_fitq_strict_layout() {
    const FitqCodeSpec& t2 = kFitqCodeSpecs[0];
    const std::string   ex = "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[";
    auto make = [&](const std::vector<int>& order) {
        FitqBuilder b;
        for (int i : order) {
            if (i == 0) b.add("a", ex + "10],\"dtype\":\"U8\"", {{"data", 10}});
            if (i == 1) b.add("b", packedrow_fields(t2, 2, 32), {{"scale", 4}, {"streams", 16}});
            if (i == 2) b.add("c", ex + "3],\"dtype\":\"U8\"", {{"data", 3}});
        }
        return b;
    };
    FitqParseOptions strict = pr_opts();
    strict.strict_layout    = true;
    {
        FitqBuilder b = make({0, 1, 2});  // a:[0,10) b.scale:[64,4) b.streams:[128,16) c:[192,3)
        FitqInfo    info;
        CHECK(fitq_ok(b, b.header_text(), strict, &info));
        CHECK(info.gaps.size() == 3);
        CHECK(info.gaps[0].begin == 10 && info.gaps[0].end == 64);
        CHECK(info.gaps[1].begin == 68 && info.gaps[1].end == 128);
        CHECK(info.gaps[2].begin == 144 && info.gaps[2].end == 192);
        CHECK(info.payload_end == 195);
        FitqInfo plain;
        CHECK(fitq_ok(b, b.header_text(), pr_opts(), &plain) && plain.gaps.empty());
        // allow_overlap does not weaken strict_layout: a genuinely overlapping image is rejected.
        FitqBuilder ov;
        ov.add("a", ex + "64],\"dtype\":\"U8\"", {{"data", 64}});
        ov.add("b", ex + "64],\"dtype\":\"U8\"", {{"data", 64}});
        std::string ot = ov.header_text();
        ot.replace(ot.rfind("\"data\":[64,64]"), 14, "\"data\":[0,64] ");
        ov.max_end = 64;
        strict.allow_overlap = true;
        CHECK(!fitq_ok(ov, ot, strict));
        FitqParseOptions loose = pr_opts();
        loose.allow_overlap    = true;
        CHECK(fitq_ok(ov, ot, loose));
        strict.allow_overlap = false;
    }
    {   // Insertion (== offset) order differs from name order: default accepts, strict rejects.
        FitqBuilder b = make({2, 1, 0});
        CHECK(fitq_ok(b, b.header_text()));
        CHECK(!fitq_ok(b, b.header_text(), strict));
    }
    {   // An extra 64 B hole before the last part.
        FitqBuilder b = make({0, 1, 2});
        std::string t = b.header_text();
        const auto  p = t.find("\"data\":[192,3]");
        CHECK(p != std::string::npos);
        t.replace(p, 14, "\"data\":[256,3]");
        b.max_end = 259;
        CHECK(fitq_ok(b, t));
        CHECK(!fitq_ok(b, t, strict));
    }
    {   // A lone record starting at offset 0 has no gaps.
        FitqBuilder b;
        b.add("a", ex + "10],\"dtype\":\"U8\"", {{"data", 10}});
        FitqInfo info;
        CHECK(fitq_ok(b, b.header_text(), strict, &info) && info.gaps.empty());
    }
}

void test_fitq_nested_duplicate_keys() {
    const FitqBuilder b = make_fitq_all_kinds();
    auto accepts = [&](const std::string& extra) { return fitq_ok(b, b.header_text(extra)); };
    CHECK(accepts(",\"model\":{\"model_type\":\"m\",\"config\":{\"a\":1}}"));
    CHECK(!accepts(",\"model\":{\"model_type\":\"m\",\"model_type\":\"n\"}"));
    CHECK(!accepts(",\"model\":{\"config\":{\"a\":1,\"a\":2}}"));
    CHECK(!accepts(",\"model\":{\"config\":{\"l\":[{\"a\":1,\"a\":2}]}}"));
    CHECK(accepts(",\"model\":{\"config\":{\"l\":[{\"a\":1},{\"a\":2}]}}"));
    CHECK(!accepts(",\"model\":{\"config_sha256\":\"x\",\"config_sha256\":\"x\"}"));
    CHECK(!accepts(",\"model\":{},\"model\":{}"));
    // meta.names: duplicate with the count still 4 / duplicate of an unknown extra key.
    {
        std::string t = b.header_text();
        const std::string names = "\"names\":{\"layers\":\"l\",\"experts\":\"e\",\"embedding\":\"emb\",\"head\":\"h\"}";
        const auto        p     = t.find(names);
        CHECK(p != std::string::npos);
        std::string t2 = t;
        t2.replace(p, names.size(), "\"names\":{\"layers\":\"l\",\"layers\":\"l\",\"embedding\":\"emb\",\"head\":\"h\"}");
        CHECK(!fitq_ok(b, t2));
        CHECK(fitq_ok(b, t));
    }
    // Drafter (+ target) and the 1:1 tensor_sha256 map.
    const std::string tgt = "{\"model_type\":\"m\",\"config_sha256\":\"" + hex64('f') + "\"}";
    CHECK(accepts(",\"drafter\":{\"target\":" + tgt + "}"));
    CHECK(!accepts(",\"drafter\":{\"target\":" + tgt + ",\"target\":" + tgt + "}"));
    CHECK(!accepts(",\"drafter\":{\"target\":{\"model_type\":\"m\",\"config_sha256\":\"" + hex64('f') +
                   "\",\"config_sha256\":\"" + hex64('f') + "\"}}"));
    {
        std::string t = b.header_text();
        const auto  p = t.find("\"emb\":\"" + hex64('b') + "\"");
        CHECK(p != std::string::npos);
        t.insert(p, "\"emb\":\"" + hex64('b') + "\",");
        CHECK(!fitq_ok(b, t));  // duplicate key in meta.tensor_sha256
    }
    // A forward-compat (unknown) record is still deep-checked: duplicate inside an unrecognized nested value.
    {
        FitqBuilder u;
        u.add("x", "\"kind\":\"future\",\"layer\":0,\"role\":\"r\",\"shape\":[1],\"zz\":{\"a\":1,\"b\":{\"c\":[1]}}", {{"data", 1}});
        FitqInfo i;
        CHECK(fitq_ok(u, u.header_text(), {}, &i) && i.records[0].is_unknown);
        FitqBuilder v;
        v.add("x", "\"kind\":\"future\",\"layer\":0,\"role\":\"r\",\"shape\":[1],\"zz\":{\"a\":1,\"b\":{\"c\":[1],\"c\":[2]}}", {{"data", 1}});
        CHECK(!fitq_ok(v, v.header_text()));
    }
    // Excessive nesting is rejected (bounded recursion).
    {
        std::string deep;
        for (int i = 0; i < 200; ++i) deep += "[";
        for (int i = 0; i < 200; ++i) deep += "]";
        CHECK(!accepts(",\"model\":{\"config\":{\"d\":" + deep + "}}"));
        std::string ok;
        for (int i = 0; i < 20; ++i) ok += "[";
        for (int i = 0; i < 20; ++i) ok += "]";
        CHECK(accepts(",\"model\":{\"config\":{\"d\":" + ok + "}}"));
    }
}

void test_fitq_model_type_source() {
    const FitqBuilder b = make_fitq_all_kinds();
    FitqInfo          i;
    CHECK(fitq_ok(b, b.header_text(), {}, &i) && i.meta.model_type.empty() && !i.meta.model_type_from_config);
    CHECK(fitq_ok(b, b.header_text(",\"model\":{\"model_type\":\"yy\",\"config\":{\"model_type\":\"zz\"}}"), {}, &i));
    CHECK(i.meta.model_type == "yy" && !i.meta.model_type_from_config);
    CHECK(fitq_ok(b, b.header_text(",\"model\":{\"config\":{\"model_type\":\"zz\"}}"), {}, &i));
    CHECK(i.meta.model_type == "zz" && i.meta.model_type_from_config);
}

void test_find_json_member_span() {
    const std::string t = R"({"a":1,"b" : {"c":"}"} ,"d":[1,{"e":2}],"f\"g":true,"h":null,"i":"x\\","j":12 ,"k":"{[" })";
    auto get = [&](std::string_view key, size_t at = 0) -> std::string {
        JsonSpan s;
        if (!find_json_member_span(t, at, key, &s)) return "<none>";
        return t.substr(s.begin, s.size());
    };
    CHECK(get("a") == "1");
    CHECK(get("b") == "{\"c\":\"}\"}");
    CHECK(get("d") == "[1,{\"e\":2}]");
    CHECK(get("f\"g") == "true");
    CHECK(get("h") == "null");
    CHECK(get("i") == "\"x\\\\\"");
    CHECK(get("j") == "12");
    CHECK(get("k") == "\"{[\"");
    CHECK(get("zz") == "<none>" && get("c") == "<none>" && get("e") == "<none>");
    // nested lookup from the value's own '{'
    {
        JsonSpan b;
        CHECK(find_json_member_span(t, 0, "b", &b));
        JsonSpan c;
        CHECK(find_json_member_span(t, b.begin, "c", &c) && t.substr(c.begin, c.size()) == "\"}\"");
    }
    // Escaped key spellings are decoded (\u0061 == a; \/ ; surrogate pair).
    const std::string e = R"({"\u0061x":7,"p\/q":8,"\ud83d\ude00":9})";
    JsonSpan          s;
    CHECK(find_json_member_span(e, 0, "ax", &s) && e.substr(s.begin, s.size()) == "7");
    CHECK(find_json_member_span(e, 0, "p/q", &s) && e.substr(s.begin, s.size()) == "8");
    CHECK(find_json_member_span(e, 0, "\xF0\x9F\x98\x80", &s) && e.substr(s.begin, s.size()) == "9");
    CHECK(!find_json_member_span(e, 0, "\\u0061x", &s));
    // Degenerate inputs fail closed.
    CHECK(!find_json_member_span(t, 1, "a", &s));                  // not at '{'
    CHECK(!find_json_member_span(t, t.size(), "a", &s));
    CHECK(!find_json_member_span("{\"a\":{\"b\":", 0, "a", &s));   // truncated value
    CHECK(!find_json_member_span("{\"a\":1", 0, "b", &s));
    CHECK(!find_json_member_span("{\"a\"", 0, "a", &s));
    CHECK(!find_json_member_span("{\"a\":1}", 0, "a", nullptr));
    CHECK(!find_json_member_span("{}", 0, "a", &s));
    CHECK(!find_json_member_span("{\"a\":}", 0, "a", &s));        // empty value is malformed, not an empty span
    CHECK(!find_json_member_span("{\"a\":,\"b\":1}", 0, "b", &s));
    CHECK(!find_json_member_span(R"({"a":1})", 0, "ab", &s)); // escaped key longer/shorter than the probe
    CHECK(!find_json_member_span(R"({"ab":1})", 0, "a", &s));
}

void test_fitq_raw_spans() {
    const FitqBuilder b = make_fitq_all_kinds();
    auto check_spans = [&](const std::string& text, const std::string& tensors_marker) {
        const auto f = b.build(text);
        FitqInfo   info;
        Status     st = parse_fitq(sp(f), f.size(), {}, &info);
        if (!st.ok()) std::fprintf(stderr, "parse_fitq: %s\n", st.message.c_str());
        CHECK(st.ok());
        auto slice = [&](JsonSpan s) {
            CHECK(s.begin <= s.end && s.end <= f.size());
            return std::string(reinterpret_cast<const char*>(f.data()) + s.begin, static_cast<size_t>(s.size()));
        };
        CHECK(slice(info.raw.json_text) == text && info.raw.json_text.begin == 16);
        const size_t tp = text.rfind(tensors_marker);
        CHECK(tp != std::string::npos);
        CHECK(slice(info.raw.tensors_json) == text.substr(tp + tensors_marker.size(), text.size() - 1 - (tp + tensors_marker.size())));
        const std::string mk = "\"meta\":";
        const size_t      mp = text.find(mk);
        CHECK(slice(info.raw.meta_json) == text.substr(mp + mk.size(), tp - 1 - (mp + mk.size())));
        const std::string sk = "\"tensor_sha256\":";
        const size_t      sp0 = text.find(sk, mp);
        const size_t      se  = text.find(",\"weights_sha256\":", sp0);
        CHECK(slice(info.raw.tensor_sha256_json) == text.substr(sp0 + sk.size(), se - (sp0 + sk.size())));
        CHECK(slice(info.raw.weights_sha256_hex) == hex64('c') && slice(info.raw.signature_hex) == hex64('d'));
        CHECK(info.meta.weights_sha256 == hex64('c') && info.meta.signature == hex64('d'));
        // The spans reproduce the weights_sha256 preimage and the signature-zeroed text.
        const std::string pre = "{\"tensor_sha256\":" + slice(info.raw.tensor_sha256_json) + ",\"tensors\":" +
                                slice(info.raw.tensors_json) + "}";
        CHECK(pre.find("\"tensor_sha256\":{") == 1 && pre.back() == '}');
    };
    check_spans(b.header_text(), "\"tensors\":");
    // Decoys before the real members: braces / quotes / escaped backslash / member names inside strings.
    {
        std::string t = b.header_text();
        const auto  p = t.find("\"meta\":{");
        t.insert(p + 8, "\"snapshot\":\"x\\\"}{,\\\"tensors\\\":[1]\\\\\",\"model\":{\"config\":{\"a\":[{\"b\":\"}\"}],\"c\":1.5e3}},");
        check_spans(t, "\"tensors\":");
    }
    // Escape-spelled member key.
    {
        std::string t = b.header_text();
        const auto  p = t.rfind("\"tensors\":");
        t.replace(p, 10, "\"\\u0074ensors\":");
        check_spans(t, "\"\\u0074ensors\":");
    }
    // Escaped hex digits in signature are refused (the span would not be 64 raw bytes).
    {
        std::string t = b.header_text();
        const auto  p = t.find("\"signature\":\"d");
        CHECK(p != std::string::npos);
        t.replace(p + 13, 1, "\\u0064");
        CHECK(!fitq_ok(b, t));
    }
    // The `"signature":"` marker must occur exactly once, at meta.signature (both consumers zero the bytes after it).
    {
        CHECK(!fitq_ok(b, b.header_text(",\"model\":{\"signature\":\"x\"}")));  // nested second marker
        std::string t = b.header_text();
        const auto  p = t.find("\"signature\":\"");
        CHECK(p != std::string::npos);
        t.replace(p, 13, "\"signature\": \"");                                  // whitespace: marker absent
        CHECK(!fitq_ok(b, t));
        std::string u = b.header_text();
        u.replace(u.find("\"signature\""), 11, "\"\\u0073ignature\"");           // escape-spelled key: marker absent
        CHECK(!fitq_ok(b, u));
    }
    // Spans survive trailing padding: json_text excludes it.
    {
        const auto f = b.build();
        FitqInfo   info;
        CHECK(parse_fitq(sp(f), f.size(), {}, &info).ok());
        CHECK(info.raw.json_text.end <= info.data_start && info.raw.json_text.end == 16 + b.header_text().size());
    }
}

} // namespace

int main() {
    test_fitq_code_table_and_ring_words();
    test_fitq_packedrow();
    test_fitq_record_metadata_fields();
    test_fitq_enforce_engine_blocks();
    test_fitq_strict_layout();
    test_fitq_nested_duplicate_keys();
    test_fitq_model_type_source();
    test_find_json_member_span();
    test_fitq_raw_spans();
    test_frozen_layout();
    test_decode_v1();
    test_decode_v2_and_identity_mapping();
    test_decode_rejections();
    test_decode_bytes_truncation();
    test_layout_and_desc_validators();
    test_overlays();
    test_fitq_roundtrip();
    test_fitq_prefix_guards();
    test_fitq_semantic_rejections();
    test_fitq_packed_size_overflow();
    test_fitq_forward_compat_unknowns();
    test_safetensors_roundtrip();
    test_safetensors_dtype_table();
    test_safetensors_prefix_guards();
    test_safetensors_truncation();
    test_safetensors_semantic_rejections();
    std::puts("test_format: ALL PASS");
    return 0;
}
