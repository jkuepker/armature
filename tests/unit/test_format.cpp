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
    CHECK(decode_bundle_header(make_header_v2(kDynamoMagic, 4, 4), &di).ok());
    CHECK(decode_bundle_header(make_header_v2(kStatorMagic, 4, 4), &si).ok());
    CHECK(di.tokenizer == tokenizers::kHfBpeMuseGlimmer && di.family == families::kMuseGlimmer);
    CHECK(si.tokenizer == tokenizers::kHfBpeDeepSeekV41);

    // Family wire ids round-trip with armature::family_wire_id; unknown ids keep the raw value.
    for (uint16_t w = 1; w <= 5; ++w) {
        CHECK(family_wire_id(family_from_wire_id(w)) == w);
    }
    CHECK(family_from_wire_id(0).empty() && family_from_wire_id(6).empty());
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

} // namespace

int main() {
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
