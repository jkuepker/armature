// tests/property/prop_format.cpp — deterministic-seed randomized property tests for armature_format.
//
// Properties (AGENTS.md invariant 6; every trial derives from one printed seed):
//   P1  v1 decode is invariant under arbitrary garbage in bytes 18..19 and 344..4095.
//   P2  decode_bundle_header accepts iff an INDEPENDENT 128-bit-arithmetic oracle accepts, across random
//       and boundary (0, 1, 2^63, UINT64_MAX, +-1 of page multiples) field values — no wraparound escapes.
//   P3  random valid safetensors files round-trip exactly (names, dtypes, shapes, offsets, metadata).
//   P4  random huge / corrupt length prefixes (safetensors N, FITQ H) fail without allocating or throwing.
//   P5  every strict prefix of a valid safetensors / FITQ file is rejected (truncation), as is a buffer
//       shorter than the declared header.
//   P6  random corruption (byte flips) of valid images never crashes / throws; accepted results satisfy
//       the format invariants (offsets in bounds, sizes consistent, non-overlap).
//   P7  an injected unknown dtype string / out-of-range extent / duplicated name always rejects.
//
// Reproduce a failure with ARMATURE_PROP_SEED=<seed> ARMATURE_PROP_TRIALS=<n>.

#include "armature/format.hpp"

#include "../format_fixtures.hpp"
#include "../test_check.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace armature;
using namespace armature::format;
using namespace armature::testfmt;

namespace {

using u128 = unsigned __int128;
constexpr uint64_t kU64Max = std::numeric_limits<uint64_t>::max();

uint64_t g_seed   = 0x5EEDF0A11CE5ULL;
int      g_trials = 400;

std::span<const uint8_t> sp(const std::vector<uint8_t>& v) { return {v.data(), v.size()}; }

uint64_t env_u64(const char* name, uint64_t def) {
    const char* v = std::getenv(name);
    return v ? std::strtoull(v, nullptr, 0) : def;
}

// Boundary-biased u64.
uint64_t pick_u64(Rng& r) {
    switch (r.below(8)) {
        case 0: return 0;
        case 1: return 1;
        case 2: return kU64Max;
        case 3: return uint64_t{1} << 63;
        case 4: return (r.below(1u << 20)) * kPageAlign;                       // page multiples
        case 5: return (r.below(1u << 20)) * kPageAlign + r.below(3) - 1;      // +-1 of page multiples
        case 6: return kU64Max - r.below(40000);                               // near wraparound
        default: return r.next();
    }
}

void fill_random(Rng& r, uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(r.next());
}

// ---- P1 ----------------------------------------------------------------------------------------
bool same_info(const BundleInfo& a, const BundleInfo& b) {
    return a.flavor == b.flavor && a.format_version == b.format_version && a.family == b.family &&
           a.family_wire == b.family_wire && a.tokenizer == b.tokenizer && a.weight_tier == b.weight_tier &&
           a.draft_tier == b.draft_tier && a.flags == b.flags && a.wired_data_offset == b.wired_data_offset &&
           a.wired_data_bytes == b.wired_data_bytes && a.unwired_data_offset == b.unwired_data_offset &&
           a.unwired_data_bytes == b.unwired_data_bytes && a.total_file_bytes == b.total_file_bytes &&
           a.model_fp == b.model_fp;
}

void prop_v1_ignores_reserved_and_padding() {
    Rng r(g_seed ^ 0x01);
    for (int t = 0; t < g_trials; ++t) {
        BundleHeader h = r.coin() ? make_header_v1(kDynamoMagic) : make_header_v1(kStatorMagic);
        h.weight_tier = static_cast<uint8_t>(r.next());
        h.draft_tier  = static_cast<uint8_t>(r.next());
        h.flags       = static_cast<uint32_t>(r.next());
        fill_random(r, h.model_fp_blake3, sizeof(h.model_fp_blake3));
        BundleInfo base;
        CHECK(decode_bundle_header(h, &base).ok());

        auto bytes = header_bytes(h);
        fill_random(r, bytes.data() + 18, 2);
        fill_random(r, bytes.data() + 344, 4096 - 344);
        BundleInfo noisy;
        Status     st = decode_bundle_header_bytes(sp(bytes), &noisy);
        if (!st.ok()) std::fprintf(stderr, "seed=%llu trial=%d: %s\n", (unsigned long long)g_seed, t, st.message.c_str());
        CHECK(st.ok());
        CHECK(same_info(base, noisy));
        CHECK(noisy.family == families::kInkling2 && noisy.unwired_data_bytes == 0 && noisy.unwired_data_offset == 0);
    }
}

// ---- P2 ----------------------------------------------------------------------------------------
bool within128(uint64_t off, uint64_t len, uint64_t limit) { return static_cast<u128>(off) + len <= limit; }

// Independent oracle: returns true iff the header must be accepted.
bool oracle_accepts(const BundleHeader& h) {
    const bool magic_ok = std::memcmp(h.magic, kStatorMagic, 8) == 0 || std::memcmp(h.magic, kDynamoMagic, 8) == 0;
    if (!magic_ok || h.header_size != 4096 || h.tensor_desc_size != 256) return false;
    if (h.data_offset % 16384 != 0) return false;
    if (!within128(h.data_offset, h.data_bytes, h.total_file_bytes)) return false;
    if (h.format_version == 1) return true;
    if (h.format_version != 2) return false;
    if (h.model_family == 0 || h.tokenizer_kind == 0) return false;
    if (h.data_bytes % 16384 != 0) return false;
    for (uint8_t b : h.v2_reserved) {
        if (b != 0) return false;
    }
    if (h.unwired_data_bytes != 0) {
        if (h.unwired_data_offset % 16384 != 0 || h.unwired_data_bytes % 16384 != 0) return false;
        if (static_cast<u128>(h.unwired_data_offset) < static_cast<u128>(h.data_offset) + h.data_bytes) return false;
        return within128(h.unwired_data_offset, h.unwired_data_bytes, h.total_file_bytes);
    }
    return h.unwired_data_offset == 0;
}

void prop_decode_matches_oracle() {
    Rng      r(g_seed ^ 0x02);
    int      accepted = 0, rejected = 0;
    for (int t = 0; t < g_trials * 10; ++t) {
        BundleHeader h = make_header_v2(r.coin() ? kStatorMagic : kDynamoMagic, static_cast<uint16_t>(r.below(8)),
                                        static_cast<uint8_t>(r.below(7)));
        h.format_version = r.below(10) == 0 ? static_cast<uint32_t>(r.below(5)) : (r.coin() ? 1u : 2u);
        // Mostly-valid geometry with random boundary mutations.
        h.data_offset      = r.below(4) == 0 ? pick_u64(r) : kPageAlign * r.below(4);
        h.data_bytes       = r.below(4) == 0 ? pick_u64(r) : kPageAlign * r.below(4);
        h.total_file_bytes = r.below(4) == 0 ? pick_u64(r) : kPageAlign * r.below(12);
        h.unwired_data_offset = r.below(3) == 0 ? pick_u64(r) : kPageAlign * r.below(8);
        h.unwired_data_bytes  = r.below(3) == 0 ? pick_u64(r) : kPageAlign * r.below(4);
        if (r.below(12) == 0) h.header_size = static_cast<uint32_t>(r.below(3) + 4095);
        if (r.below(12) == 0) h.tensor_desc_size = static_cast<uint32_t>(r.below(3) + 255);
        if (r.below(16) == 0) h.magic[r.below(8)] ^= 0x20;
        if (r.below(16) == 0) h.v2_reserved[r.below(7)] = static_cast<uint8_t>(r.below(3));
        BundleInfo info;
        const Status st = decode_bundle_header(h, &info);
        const bool want = oracle_accepts(h);
        if (st.ok() != want) {
            std::fprintf(stderr, "seed=%llu trial=%d oracle=%d got=%d (%s)\n", (unsigned long long)g_seed, t, want,
                         st.ok(), st.message.c_str());
        }
        CHECK(st.ok() == want);
        if (want) {
            ++accepted;
            // Decoded slabs are always inside the file (no wraparound).
            CHECK(within128(info.wired_data_offset, info.wired_data_bytes, info.total_file_bytes));
            CHECK(info.unwired_data_bytes == 0 ||
                  within128(info.unwired_data_offset, info.unwired_data_bytes, info.total_file_bytes));
        } else {
            ++rejected;
        }
    }
    CHECK(accepted > 50 && rejected > 50);  // the generator actually exercises both outcomes
}

// ---- P3 ----------------------------------------------------------------------------------------
const char* const kDtypes[] = {"BOOL", "U8", "I8", "U16", "I16", "U32", "I32", "U64", "I64",
                               "F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2"};

std::vector<StSpec> random_specs(Rng& r, size_t max_tensors = 12) {
    std::vector<StSpec> specs;
    const size_t        n = 1 + r.below(max_tensors);
    for (size_t i = 0; i < n; ++i) {
        StSpec s;
        s.name  = "layer" + std::to_string(i) + "." + std::to_string(r.below(1000)) + ".w";
        s.dtype = kDtypes[r.below(15)];
        const size_t rank = r.below(4);
        for (size_t d = 0; d < rank; ++d) s.shape.push_back(1 + r.below(6));  // every tensor non-empty
        specs.push_back(std::move(s));
    }
    return specs;
}

void prop_safetensors_roundtrip() {
    Rng r(g_seed ^ 0x03);
    for (int t = 0; t < g_trials; ++t) {
        const auto specs = random_specs(r);
        std::vector<std::pair<std::string, std::string>> meta;
        for (size_t i = 0, n = r.below(3); i < n; ++i) meta.emplace_back("k" + std::to_string(i), "v" + std::to_string(r.below(99)));
        uint64_t   data_bytes = 0;
        const auto file       = build_safetensors(specs, meta, &data_bytes);
        SafetensorsInfo info;
        Status          st = parse_safetensors(sp(file), file.size(), &info);
        if (!st.ok()) std::fprintf(stderr, "seed=%llu trial=%d: %s\n", (unsigned long long)g_seed, t, st.message.c_str());
        CHECK(st.ok());
        CHECK(info.tensors.size() == specs.size() && info.metadata == meta);
        uint64_t expect_off = 0, total = 0;
        for (const auto& s : specs) {
            const SafetensorsTensorInfo* ti = info.find(s.name);
            CHECK(ti != nullptr);
            CHECK(safetensors_dtype_name(ti->dtype) == s.dtype && ti->shape == s.shape);
            uint64_t numel = 1;
            for (uint64_t d : s.shape) numel *= d;
            CHECK(ti->nbytes() == numel * safetensors_dtype_size(ti->dtype));
            CHECK(ti->data_begin == expect_off);  // build_safetensors lays out contiguously in spec order
            CHECK(ti->file_offset == info.data_offset + ti->data_begin);
            CHECK(ti->file_offset + ti->nbytes() <= file.size());
            expect_off = ti->data_end;
            total += ti->nbytes();
        }
        CHECK(total == data_bytes && file.size() == info.data_offset + data_bytes);
    }
}

// ---- P4 ----------------------------------------------------------------------------------------
void prop_huge_lengths_rejected_cheaply() {
    Rng r(g_seed ^ 0x04);
    for (int t = 0; t < g_trials * 5; ++t) {
        // safetensors: random N with a tiny buffer and a random claimed file size.
        std::vector<uint8_t> p;
        const uint64_t       n          = pick_u64(r);
        const uint64_t       file_bytes = r.coin() ? pick_u64(r) : 8 + r.below(64);
        put_le64(&p, n);
        const size_t extra = r.below(48);
        for (size_t i = 0; i < extra; ++i) p.push_back(static_cast<uint8_t>(r.next()));
        SafetensorsInfo info;
        const Status    st = parse_safetensors(sp(p), file_bytes, &info);
        // Accepting requires the whole declared header to be present in the buffer.
        if (st.ok()) {
            CHECK(n >= 2 && n <= kSafetensorsMaxHeaderBytes && n <= file_bytes - 8 && n + 8 <= p.size());
        }
        uint64_t     out = 0;
        const Status ps  = parse_safetensors_prefix(sp(p), file_bytes, &out);
        CHECK(ps.ok() == (file_bytes >= 8 && n != 0 && n <= kSafetensorsMaxHeaderBytes && n <= file_bytes - 8));

        // FITQ: random H.
        std::vector<uint8_t> f = {'F', 'I', 'T', 'Q', 1, 0, 0, 0};
        const uint64_t       h  = r.coin() ? pick_u64(r) : (r.below(64) * 64 + 48);
        put_le64(&f, h);
        const size_t fextra = r.below(200);
        for (size_t i = 0; i < fextra; ++i) f.push_back(static_cast<uint8_t>(r.next()));
        const uint64_t ffile = r.coin() ? pick_u64(r) : 16 + h + r.below(128);
        FitqInfo       fi;
        const Status   fs = parse_fitq(sp(f), ffile, {}, &fi);
        if (fs.ok()) {
            CHECK(h > 0 && h <= kFitqMaxHeaderBytes && (16 + h) % 64 == 0 && 16 + h <= ffile && 16 + h <= f.size());
        }
        uint64_t     fo = 0;
        const Status fps = parse_fitq_prefix(sp(f), ffile, &fo);
        CHECK(fps.ok() == (ffile >= 64 && h != 0 && h <= kFitqMaxHeaderBytes && (16 + h) % 64 == 0 && 16 + h <= ffile));
    }
}

// ---- P5 ----------------------------------------------------------------------------------------
void prop_truncation_rejected() {
    Rng r(g_seed ^ 0x05);
    const int trials = g_trials / 8 + 1;
    for (int t = 0; t < trials; ++t) {
        const auto      file = build_safetensors(random_specs(r, 5), {{"m", "x"}});
        SafetensorsInfo info;
        CHECK(parse_safetensors(sp(file), file.size(), &info).ok());
        for (size_t len = 0; len < file.size(); ++len) {
            CHECK(!parse_safetensors({file.data(), len}, len, &info).ok());
            if (len < 8 + info.header_bytes) CHECK(!parse_safetensors({file.data(), len}, file.size(), &info).ok());
        }
    }
    // FITQ: random record subsets.
    for (int t = 0; t < trials; ++t) {
        FitqBuilder b;
        const size_t n = 1 + r.below(4);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t len = 1 + r.below(200);
            b.add("t" + std::to_string(i),
                  "\"kind\":\"exact\",\"layer\":" + std::to_string(i) + ",\"role\":\"r\",\"shape\":[" + std::to_string(len) +
                      "],\"dtype\":\"U8\"",
                  {{"data", len}});
        }
        const auto file = b.build();
        FitqInfo   info;
        Status     st = parse_fitq(sp(file), file.size(), {}, &info);
        if (!st.ok()) std::fprintf(stderr, "seed=%llu trial=%d: %s\n", (unsigned long long)g_seed, t, st.message.c_str());
        CHECK(st.ok());
        CHECK(info.records.size() == n);
        for (size_t len = 0; len < file.size(); ++len) {
            CHECK(!parse_fitq({file.data(), len}, len, {}, &info).ok());
            if (len < info.data_start) CHECK(!parse_fitq({file.data(), len}, file.size(), {}, &info).ok());
        }
    }
}

// ---- P6 ----------------------------------------------------------------------------------------
void prop_corruption_never_crashes_and_accepts_only_sane() {
    Rng r(g_seed ^ 0x06);
    for (int t = 0; t < g_trials; ++t) {
        auto st_file = build_safetensors(random_specs(r, 6), {{"a", "b"}});
        const size_t flips = 1 + r.below(4);
        for (size_t i = 0; i < flips; ++i) {
            // Bias toward the header region (prefix + JSON), where structure lives.
            const size_t hi = r.coin() ? std::min<size_t>(st_file.size(), 160) : st_file.size();
            st_file[r.below(hi)] = static_cast<uint8_t>(r.next());
        }
        SafetensorsInfo si;
        if (parse_safetensors(sp(st_file), st_file.size(), &si).ok()) {
            uint64_t prev_end = 0;
            for (const auto& ti : si.tensors) {
                CHECK(ti.data_begin >= prev_end && ti.data_end >= ti.data_begin);
                CHECK(ti.file_offset + ti.nbytes() <= st_file.size());
                uint64_t numel = 1;
                for (uint64_t d : ti.shape) numel *= d;  // accepted => no overflow
                CHECK(numel * safetensors_dtype_size(ti.dtype) == ti.nbytes());
                prev_end = std::max(prev_end, ti.data_end);
            }
        }

        FitqBuilder fb = make_fitq_all_kinds();
        auto        ff = fb.build();
        for (size_t i = 0, n = 1 + r.below(3); i < n; ++i) {
            const size_t hi = r.coin() ? std::min<size_t>(ff.size(), 300) : ff.size();
            ff[r.below(hi)] = static_cast<uint8_t>(r.next());
        }
        FitqInfo fi;
        if (parse_fitq(sp(ff), ff.size(), {}, &fi).ok()) {
            CHECK(fi.data_start + fi.payload_end == ff.size());
            for (const auto& rec : fi.records) {
                for (const auto& part : rec.parts) {
                    CHECK(part.offset % 64 == 0 && part.nbytes > 0);
                    CHECK(part.offset + part.nbytes <= fi.payload_end);
                }
            }
        }

        // Random raw header bytes must also be handled (no crash, valid Status).
        std::vector<uint8_t> hb(4096);
        fill_random(r, hb.data(), hb.size());
        if (r.coin()) std::memcpy(hb.data(), r.coin() ? kStatorMagic : kDynamoMagic, 8);
        BundleInfo bi;
        (void)decode_bundle_header_bytes(sp(hb), &bi);
    }
}

// ---- P7 ----------------------------------------------------------------------------------------
void prop_injected_faults_reject() {
    Rng r(g_seed ^ 0x07);
    for (int t = 0; t < g_trials; ++t) {
        auto       specs = random_specs(r, 6);
        const auto good  = build_safetensors(specs);
        SafetensorsInfo info;
        CHECK(parse_safetensors(sp(good), good.size(), &info).ok());

        const size_t victim = r.below(specs.size());
        // (a) unknown dtype spelling
        {
            auto bad = specs;
            static const char* const kBadDtypes[] = {"F4", "f32", "BF16 ", "I128", "", "FP8", "F8_E4M3FN", "bfloat16"};
            bad[victim].dtype = kBadDtypes[r.below(8)];
            // build_safetensors sizes via parse (Unknown => 0 bytes), so offsets stay self-consistent.
            const auto f = build_safetensors(bad);
            CHECK(!parse_safetensors(sp(f), f.size(), &info).ok());
        }
        // (b) data section one byte too short
        {
            const auto f = std::vector<uint8_t>(good.begin(), good.end() - 1);
            CHECK(!parse_safetensors(sp(f), f.size(), &info).ok());
        }
        // (c) duplicated tensor name
        if (specs.size() > 1) {
            auto dup = specs;
            dup[(victim + 1) % dup.size()].name = dup[victim].name;
            const auto f = build_safetensors(dup);
            CHECK(!parse_safetensors(sp(f), f.size(), &info).ok());
        }
        // (d) dtype size mismatch: claim a wider dtype with the same offsets
        {
            auto json_specs = specs;
            json_specs[victim].dtype = "U8";
            auto f = build_safetensors(json_specs);
            // Re-label to F64 in place: numel >= 1, so 8 * numel can never equal the U8 extent.
            std::string json(f.begin() + 8, f.begin() + 8 + static_cast<long>(read_le64(f.data())));
            const std::string needle = "\"" + json_specs[victim].name + "\":{\"dtype\":\"U8\"";
            const size_t      pos    = json.find(needle);
            CHECK(pos != std::string::npos);
            json.replace(pos, needle.size(), "\"" + json_specs[victim].name + "\":{\"dtype\":\"F64\"");
            const auto g = raw_safetensors(json, f.size() - 8 - read_le64(f.data()));
            CHECK(!parse_safetensors(sp(g), g.size(), &info).ok());
        }
    }
}

// ---- P8 (regression: packed streams-size u64 wraparound) -----------------------------------------------
void prop_fitq_packed_size_never_wraps() {
    Rng r(g_seed ^ 0x08);
    int accepted = 0, rejected = 0;
    for (int t = 0; t < g_trials * 2; ++t) {
        // Multiples of 16 biased near 2^36 so that tiles = a*b crosses 2^64 about half the time.
        auto pick_dim = [&]() -> uint64_t {
            const uint64_t a = r.coin() ? (uint64_t{1} << (30 + r.below(6))) + r.below(5) : 1 + r.below(1u << 20);
            return a * 16;
        };
        const uint64_t n = pick_dim(), k = pick_dim();
        const u128     tiles = static_cast<u128>(n / 16) * (k / 16);
        const u128     want  = tiles * 16 * 4;  // t2: W = 16 words
        uint64_t       streams;
        if (r.coin() && want < (u128{1} << 62)) streams = static_cast<uint64_t>(want);          // consistent
        else if (r.coin()) streams = static_cast<uint64_t>(want);                                // wrapped / truncated
        else streams = 64 * (1 + r.below(1000));                                                 // arbitrary
        if (streams >= (uint64_t{1} << 62)) streams = 64;  // keep the builder's cursor arithmetic overflow-free

        FitqBuilder b;
        b.add_packed_t2("p", n, k, streams, 2 * n);
        uint64_t   file_bytes = 0;
        const auto img        = b.build_header_only(&file_bytes);
        FitqInfo   info;
        const bool ok = parse_fitq(sp(img), file_bytes, {}, &info).ok();
        if (ok) {
            ++accepted;
            CHECK(static_cast<u128>(streams) == want);  // accepted => streams == tiles * W * 4 exactly (128-bit oracle)
        } else {
            ++rejected;
        }
        if (static_cast<u128>(streams) == want && want < (u128{1} << 62)) CHECK(ok);  // and the converse
    }
    CHECK(accepted > 20 && rejected > 20);
}

// ---- P9 (flavor-aware family wire ids) -------------------------------------------------------------
void prop_family_flavor_aware() {
    Rng r(g_seed ^ 0x09);
    // Independent oracle tables, index = wire id (0 and 6+ are unassigned).
    const std::string_view stator[6] = {"", families::kInkling2, families::kQwen4, families::kDeepSeekV41,
                                        families::kMuseGlimmer, families::kNemoChonk};
    const std::string_view dynamo[6] = {"", families::kInkling2, families::kQwen4, families::kMuseGlimmer, "", ""};
    int                    known = 0;
    for (int t = 0; t < g_trials * 4; ++t) {
        const uint16_t     w  = r.below(3) == 0 ? static_cast<uint16_t>(r.below(8)) : static_cast<uint16_t>(r.next());
        const BundleFlavor f  = r.coin() ? BundleFlavor::Stator : BundleFlavor::Dynamo;
        const std::string_view want = w > 5 ? std::string_view{} : (f == BundleFlavor::Stator ? stator[w] : dynamo[w]);
        CHECK(family_from_wire_id(f, w) == want);
        CHECK(family_from_wire_id(w) == family_from_wire_id(BundleFlavor::Stator, w));
        if (w == 0) continue;
        const uint8_t tok = static_cast<uint8_t>(1 + r.below(255));
        const BundleHeader h = f == BundleFlavor::Stator ? make_header_v2(kStatorMagic, w, tok)
                                                         : make_header_v2(kDynamoMagic, w, tok);
        BundleInfo info;
        CHECK(decode_bundle_header(h, &info).ok());
        CHECK(info.flavor == f && info.family_wire == w && std::string_view(info.family) == want);
        known += !want.empty();
    }
    CHECK(known > 50);
}

// ---- P10 (packedrow record sizes vs an independent oracle) -------------------------------------------
std::string pr_trellis_json(const FitqCodeSpec& s) {
    char centre[48];
    std::snprintf(centre, sizeof centre, "%.8f", s.centre());
    return "\"code\":\"" + std::string(s.name) + "\",\"effort\":\"e\",\"unit\":0.5,\"centre\":" + centre +
           ",\"L\":" + std::to_string(s.L) + ",\"kS\":" + std::to_string(s.kS) + ",\"V\":4";
}

void prop_packedrow_sizes_match_oracle() {
    Rng r(g_seed ^ 0x0A);
    int accepted = 0, rejected = 0;
    for (int t = 0; t < g_trials; ++t) {
        const FitqCodeSpec& s = kFitqCodeSpecs[r.below(7)];
        const uint64_t      rows = 1 + r.below(40);
        const int           mode = static_cast<int>(r.below(4));  // 0 ok, 1 bad streams, 2 bad scale, 3 d % 32 != 0
        const uint64_t      d    = mode == 3 ? 32 * (1 + r.below(40)) + 1 + r.below(31) : 32 * (1 + r.below(40));
        // Oracle: every ring (full 256-value tiles + one tail ring) is ceil((nvals/4) * kS / 32) u32 words.
        auto ring = [&](uint64_t nvals) { return nvals == 0 ? 0 : ((nvals / 4) * s.kS + 31) / 32; };
        const uint64_t stride  = (d / 256) * ring(256) + ring(d % 256);
        const uint64_t want    = rows * stride * 4;
        uint64_t       streams = want, scale = 2 * rows;
        if (mode == 1) streams = r.coin() || want <= 4 ? want + 4 * (1 + r.below(3)) : want - 4 * (1 + r.below(1));
        if (mode == 2) scale = r.coin() || rows == 1 ? scale + 2 : scale - 2;
        FitqBuilder b;
        b.add("lut",
              "\"kind\":\"packedrow\",\"layer\":0,\"role\":\"x\",\"shape\":[" + std::to_string(rows) + "," + std::to_string(d) +
                  "]," + pr_trellis_json(s),
              {{"scale", scale}, {"streams", streams}});
        const auto f = b.build();
        FitqInfo   info;
        FitqParseOptions pr;
        pr.accept_packedrow = true;
        const bool ok = parse_fitq(sp(f), f.size(), pr, &info).ok();
        CHECK(ok == (mode == 0));
        {   // Default options never recognize packedrow (dynamo-compatible forward-compat unknown), whatever the sizes.
            FitqInfo legacy;
            CHECK(parse_fitq(sp(f), f.size(), {}, &legacy).ok());
            CHECK(legacy.records[0].is_unknown && legacy.records[0].kind == FitqRecordKind::Unknown);
        }
        if (ok) {
            ++accepted;
            CHECK(info.records.size() == 1 && info.records[0].kind == FitqRecordKind::PackedRow);
            CHECK(info.records[0].parts[static_cast<size_t>(info.records[0].primary)].nbytes == want);
        } else {
            ++rejected;
        }
    }
    CHECK(accepted > 10 && rejected > 10);
}

// ---- P11 (duplicate keys rejected at any nesting depth) ----------------------------------------------
// Random JSON tree with unique keys; `inject_at` (>= 0) appends a duplicate of "k0" to the inject_at-th object.
std::string gen_tree(Rng& r, int depth, int inject_at, int* objects) {
    const int   idx = (*objects)++;
    const int   n   = 1 + static_cast<int>(r.below(4));
    std::string s   = "{";
    for (int i = 0; i < n; ++i) {
        if (i) s += ",";
        s += "\"k" + std::to_string(i) + "\":";
        const uint64_t pick = depth > 0 ? r.below(5) : 9;
        if (pick == 0) s += gen_tree(r, depth - 1, inject_at, objects);
        else if (pick == 1) s += "[" + gen_tree(r, depth - 1, inject_at, objects) + ",1," + gen_tree(r, depth - 1, inject_at, objects) + "]";
        else if (pick == 2) s += "\"v" + std::to_string(r.below(100)) + "\"";
        else s += std::to_string(r.below(1000));
    }
    if (idx == inject_at) s += ",\"k0\":0";
    return s + "}";
}

void prop_nested_duplicate_keys_rejected() {
    Rng               r(g_seed ^ 0x0B);
    const FitqBuilder b = make_fitq_all_kinds();
    int               dup_rejected = 0;
    for (int t = 0; t < g_trials; ++t) {
        const uint64_t tree_seed = r.next();
        Rng            count_rng(tree_seed);
        int            objects = 0;
        (void)gen_tree(count_rng, 4, -1, &objects);
        const int inject = static_cast<int>(r.below(static_cast<uint64_t>(objects)));
        Rng       clean_rng(tree_seed), dup_rng(tree_seed);
        int       o1 = 0, o2 = 0;
        const std::string clean = gen_tree(clean_rng, 4, -1, &o1);
        const std::string dup   = gen_tree(dup_rng, 4, inject, &o2);
        CHECK(o1 == objects && o2 == objects && clean != dup);
        FitqInfo   info;
        const auto ok_file  = b.build(b.header_text(",\"model\":{\"config\":" + clean + "}"));
        const auto bad_file = b.build(b.header_text(",\"model\":{\"config\":" + dup + "}"));
        CHECK(parse_fitq(sp(ok_file), ok_file.size(), {}, &info).ok());
        CHECK(!parse_fitq(sp(bad_file), bad_file.size(), {}, &info).ok());
        ++dup_rejected;
    }
    CHECK(dup_rejected == g_trials);
}

// ---- P12 (raw JSON member spans survive hostile decoys) ----------------------------------------------
void prop_raw_spans_match_text() {
    Rng               r(g_seed ^ 0x0C);
    const FitqBuilder b = make_fitq_all_kinds();
    static const char* const kAtoms[] = {"{", "}", "[", "]", ",", ":", "a", " ", "\\\"", "\\\\", "tensors", "meta", "\\u0041"};
    for (int t = 0; t < g_trials; ++t) {
        std::string junk;
        const size_t n = static_cast<size_t>(r.below(30));
        for (size_t i = 0; i < n; ++i) junk += kAtoms[r.below(sizeof(kAtoms) / sizeof(kAtoms[0]))];
        std::string decoy = "\"snapshot\":\"" + junk + "\",";
        if (r.coin()) {
            Rng         tr(r.next());
            int         objs = 0;
            decoy += "\"model\":{\"config\":" + gen_tree(tr, 3, -1, &objs) + "},";
        }
        std::string text = b.header_text();
        const auto  mp   = text.find("\"meta\":{");
        text.insert(mp + 8, decoy);
        const auto f = b.build(text);
        FitqInfo   info;
        Status     st = parse_fitq(sp(f), f.size(), {}, &info);
        if (!st.ok()) std::fprintf(stderr, "decoy parse failed: %s\n  text=%s\n", st.message.c_str(), text.c_str());
        CHECK(st.ok());
        auto slice = [&](JsonSpan s) {
            CHECK(s.begin <= s.end && s.end <= f.size());
            return std::string(reinterpret_cast<const char*>(f.data()) + s.begin, static_cast<size_t>(s.size()));
        };
        const size_t tp = text.rfind(",\"tensors\":");
        CHECK(tp != std::string::npos);
        CHECK(slice(info.raw.tensors_json) == text.substr(tp + 11, text.size() - 1 - (tp + 11)));
        const size_t meta_b = text.find("\"meta\":") + 7;
        CHECK(slice(info.raw.meta_json) == text.substr(meta_b, tp - meta_b));
        const size_t ts_b = text.find("\"tensor_sha256\":") + 16;
        const size_t ts_e = text.find(",\"weights_sha256\":", ts_b);
        CHECK(slice(info.raw.tensor_sha256_json) == text.substr(ts_b, ts_e - ts_b));
        CHECK(slice(info.raw.weights_sha256_hex) == hex64('c') && slice(info.raw.signature_hex) == hex64('d'));
        CHECK(slice(info.raw.json_text) == text);
    }
}

// ---- P13 (strict layout + gaps vs an independent oracle) ---------------------------------------------
void prop_strict_layout_matches_oracle() {
    Rng              r(g_seed ^ 0x0D);
    FitqParseOptions strict;
    strict.strict_layout = true;
    for (int t = 0; t < g_trials; ++t) {
        const size_t n = 1 + r.below(8);
        std::vector<uint64_t> sizes(n);
        for (auto& s : sizes) s = 1 + r.below(200);
        auto name = [](size_t i) { return "r0" + std::to_string(i); };  // i < 8: sorted == numeric order
        auto add  = [&](FitqBuilder& b, size_t i) {
            b.add(name(i), "\"kind\":\"exact\",\"layer\":0,\"role\":\"r\",\"shape\":[" + std::to_string(sizes[i]) + "],\"dtype\":\"U8\"",
                  {{"data", sizes[i]}});
        };
        FitqBuilder fwd;
        for (size_t i = 0; i < n; ++i) add(fwd, i);
        std::vector<JsonSpan> want;
        uint64_t              end = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t off = (end + 63) / 64 * 64;
            if (i > 0 && off > end) want.push_back({end, off});
            end = off + sizes[i];
        }
        const auto f = fwd.build();
        FitqInfo   info;
        CHECK(parse_fitq(sp(f), f.size(), strict, &info).ok());
        CHECK(info.gaps.size() == want.size() && info.payload_end == end);
        for (size_t i = 0; i < want.size(); ++i) CHECK(info.gaps[i].begin == want[i].begin && info.gaps[i].end == want[i].end);
        CHECK(parse_fitq(sp(f), f.size(), {}, &info).ok() && info.gaps.empty());
        if (n > 1) {  // reversed insertion order: valid by default, never canonical
            FitqBuilder rev;
            for (size_t i = n; i-- > 0;) add(rev, i);
            const auto g = rev.build();
            CHECK(parse_fitq(sp(g), g.size(), {}, &info).ok());
            CHECK(!parse_fitq(sp(g), g.size(), strict, &info).ok());
        }
    }
}

} // namespace

int main() {
    g_seed   = env_u64("ARMATURE_PROP_SEED", g_seed);
    g_trials = static_cast<int>(env_u64("ARMATURE_PROP_TRIALS", static_cast<uint64_t>(g_trials)));
    std::printf("prop_format: seed=%llu trials=%d (reproduce: ARMATURE_PROP_SEED=%llu ARMATURE_PROP_TRIALS=%d)\n",
                (unsigned long long)g_seed, g_trials, (unsigned long long)g_seed, g_trials);

    prop_v1_ignores_reserved_and_padding();
    prop_decode_matches_oracle();
    prop_safetensors_roundtrip();
    prop_huge_lengths_rejected_cheaply();
    prop_truncation_rejected();
    prop_corruption_never_crashes_and_accepts_only_sane();
    prop_injected_faults_reject();
    prop_fitq_packed_size_never_wraps();
    prop_family_flavor_aware();
    prop_packedrow_sizes_match_oracle();
    prop_nested_duplicate_keys_rejected();
    prop_raw_spans_match_text();
    prop_strict_layout_matches_oracle();

    std::puts("prop_format: ALL PASS");
    return 0;
}
