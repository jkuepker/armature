#pragma once

// tests/format_fixtures.hpp — shared builders for the armature_format unit + property tests.
// Hand-rolled splitmix64 (std distributions differ between libstdc++ and libc++, so they are not used).

#include "armature/format.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace armature::testfmt {

using namespace armature::format;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) { return n == 0 ? 0 : next() % n; }
    bool     coin() { return (next() & 1) != 0; }
};

// ---- bundle headers ---------------------------------------------------------
inline BundleHeader make_header_v1(const char (&magic)[8] = kDynamoMagic) {
    BundleHeader h{};
    std::memcpy(h.magic, magic, 8);
    h.format_version   = 1;
    h.header_size      = 4096;
    h.tensor_desc_size = 256;
    h.table_offset     = 4096;
    h.data_offset      = 16384;
    h.data_bytes       = 16384;
    h.total_file_bytes = 32768;
    return h;
}

inline BundleHeader make_header_v2(const char (&magic)[8] = kStatorMagic, uint16_t family = 2, uint8_t tok = 3) {
    BundleHeader h = make_header_v1(magic);
    h.format_version       = 2;
    h.model_family         = family;
    h.tokenizer_kind       = tok;
    h.unwired_data_offset  = 32768;
    h.unwired_data_bytes   = 16384;
    h.total_file_bytes     = 49152;
    return h;
}

inline std::vector<uint8_t> header_bytes(const BundleHeader& h) {
    std::vector<uint8_t> b(sizeof(h));
    std::memcpy(b.data(), &h, sizeof(h));
    return b;
}

inline BundleTensorDesc make_desc(const char* name, uint64_t off, uint64_t len) {
    BundleTensorDesc d{};
    std::memcpy(d.name, name, std::strlen(name));  // zero-initialized => NUL-terminated
    d.dtype        = 1;
    d.ndim         = 1;
    d.shape[0]     = len;
    d.data_offset  = off;
    d.byte_length  = len;
    d.scalar_scale = 1.0f;
    return d;
}

// ---- safetensors ------------------------------------------------------------
struct StSpec {
    std::string           name;
    std::string           dtype;
    std::vector<uint64_t> shape;
};

inline void put_le64(std::vector<uint8_t>* v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v->push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xFF));
}

inline std::string shape_json(const std::vector<uint64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

// Contiguous layout; returns the full file image. `*tensor_bytes` (optional) receives the data size.
inline std::vector<uint8_t> build_safetensors(const std::vector<StSpec>&                           specs,
                                              const std::vector<std::pair<std::string, std::string>>& meta = {},
                                              uint64_t* tensor_bytes = nullptr) {
    std::string json = "{";
    bool        first = true;
    if (!meta.empty()) {
        json += "\"__metadata__\":{";
        for (size_t i = 0; i < meta.size(); ++i) {
            if (i) json += ",";
            json += "\"" + meta[i].first + "\":\"" + meta[i].second + "\"";
        }
        json += "}";
        first = false;
    }
    uint64_t off = 0;
    for (const auto& sp : specs) {
        uint64_t numel = 1;
        for (uint64_t d : sp.shape) numel *= d;
        const uint64_t n = numel * safetensors_dtype_size(parse_safetensors_dtype(sp.dtype));
        if (!first) json += ",";
        first = false;
        json += "\"" + sp.name + "\":{\"dtype\":\"" + sp.dtype + "\",\"shape\":" + shape_json(sp.shape) +
                ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + n) + "]}";
        off += n;
    }
    json += "}";
    if (tensor_bytes) *tensor_bytes = off;
    std::vector<uint8_t> file;
    put_le64(&file, json.size());
    file.insert(file.end(), json.begin(), json.end());
    file.resize(file.size() + static_cast<size_t>(off), 0);
    return file;
}

// Raw (possibly hostile) header JSON + `data_bytes` of payload.
inline std::vector<uint8_t> raw_safetensors(const std::string& json, uint64_t data_bytes) {
    std::vector<uint8_t> file;
    put_le64(&file, json.size());
    file.insert(file.end(), json.begin(), json.end());
    file.resize(file.size() + static_cast<size_t>(data_bytes), 0);
    return file;
}

// ---- FITQ -------------------------------------------------------------------
inline std::string hex64(char c = 'a') { return std::string(64, c); }

struct FitqBuilder {
    std::vector<std::string> entries;   // "\"name\":{...}"
    std::vector<std::string> names;
    uint64_t                 cursor  = 0;
    uint64_t                 max_end = 0;

    // `fields` = the record's non-"parts" members, e.g. "\"kind\":\"exact\",\"layer\":0,...".
    void add(const std::string& name, const std::string& fields,
             const std::vector<std::pair<std::string, uint64_t>>& parts) {
        std::string p = "\"parts\":{";
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i) p += ",";
            cursor = (cursor + 63) / 64 * 64;
            p += "\"" + parts[i].first + "\":[" + std::to_string(cursor) + "," + std::to_string(parts[i].second) + "]";
            cursor += parts[i].second;
            if (cursor > max_end) max_end = cursor;
        }
        p += "}";
        entries.push_back("\"" + name + "\":{" + fields + "," + p + "}");
        names.push_back(name);
    }

    std::string header_text(const std::string& extra_meta = "") const {
        std::string tensors = "{", sha = "{";
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i) { tensors += ","; sha += ","; }
            tensors += entries[i];
            sha += "\"" + names[i] + "\":\"" + hex64('b') + "\"";
        }
        tensors += "}";
        sha += "}";
        return "{\"format\":\"FITQ\",\"version\":1,\"meta\":{\"tensor_sha256\":" + sha + ",\"weights_sha256\":\"" +
               hex64('c') + "\",\"signature\":\"" + hex64('d') +
               "\",\"names\":{\"layers\":\"l\",\"experts\":\"e\",\"embedding\":\"emb\",\"head\":\"h\"}" + extra_meta +
               "},\"tensors\":" + tensors + "}";
    }

    // Assembles prefix + space-padded header + zero payload of exactly `max_end` bytes.
    std::vector<uint8_t> build(const std::string& text) const {
        std::string t = text;
        while (((16 + t.size()) % 64) != 0) t.push_back(' ');
        std::vector<uint8_t> f = {'F', 'I', 'T', 'Q', 1, 0, 0, 0};
        put_le64(&f, t.size());
        f.insert(f.end(), t.begin(), t.end());
        f.resize(f.size() + static_cast<size_t>(max_end), 0);
        return f;
    }
    std::vector<uint8_t> build() const { return build(header_text()); }

    // Prefix + padded header only (NO payload allocation). `*file_bytes` = the claimed full file size.
    std::vector<uint8_t> build_header_only(uint64_t* file_bytes) const {
        std::string t = header_text();
        while (((16 + t.size()) % 64) != 0) t.push_back(' ');
        std::vector<uint8_t> f = {'F', 'I', 'T', 'Q', 1, 0, 0, 0};
        put_le64(&f, t.size());
        f.insert(f.end(), t.begin(), t.end());
        *file_bytes = f.size() + max_end;
        return f;
    }

    // One packed (t2, W = 16) record of shape [n, k] with caller-chosen `streams` / `s_row` sizes.
    void add_packed_t2(const std::string& name, uint64_t n, uint64_t k, uint64_t streams_bytes, uint64_t s_row_bytes) {
        add(name,
            "\"kind\":\"packed\",\"layer\":0,\"role\":\"x\",\"shape\":[" + std::to_string(n) + "," + std::to_string(k) +
                "],\"code\":\"t2\",\"effort\":\"e\",\"unit\":0.5,\"centre\":126.35546875,\"L\":32,\"kS\":8,\"V\":4,"
                "\"rot_in\":1,\"rot_out\":1,\"sign_in\":null",
            {{"streams", streams_bytes}, {"s_row", s_row_bytes}});
    }
};

// A representative container exercising every record kind.
inline FitqBuilder make_fitq_all_kinds() {
    FitqBuilder b;
    b.add("emb", "\"kind\":\"exact\",\"layer\":-1,\"role\":\"table\",\"shape\":[4,8],\"dtype\":\"BF16\"",
          {{"data", 64}});
    b.add("sg", "\"kind\":\"signs\",\"layer\":-1,\"role\":\"x\",\"shape\":[32],\"n\":32,\"block\":16",
          {{"bits", 4}});
    b.add("w", "\"kind\":\"plain8\",\"layer\":0,\"role\":\"x\",\"shape\":[16,32],\"rot_in\":16,\"rot_out\":1,"
               "\"sign_in\":\"sg\"",
          {{"u8", 512}, {"s_row", 32}});
    b.add("q", "\"kind\":\"int8row\",\"layer\":1,\"role\":\"x\",\"shape\":[16,8]", {{"scale", 32}, {"u8", 128}});
    b.add("p",
          "\"kind\":\"packed\",\"layer\":2,\"role\":\"x\",\"shape\":[16,16],\"code\":\"t2\",\"effort\":\"e\","
          "\"unit\":0.5,\"centre\":126.35546875,\"L\":32,\"kS\":8,\"V\":4,\"rot_in\":1,\"rot_out\":1,"
          "\"sign_in\":null",
          {{"streams", 64}, {"s_row", 32}});
    return b;
}

} // namespace armature::testfmt
