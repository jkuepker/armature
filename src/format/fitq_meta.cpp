// src/format/fitq_meta.cpp — FITQ v1.0 container prefix + header-JSON metadata (pure in-memory).
//
// Port of the reference reader's record rules (FORMAT.md §3-§5, §11.1) onto armature::Status and the
// simdjson error-code API (no exceptions). The payload is never touched, and SHA-256 integrity values
// (signature / weights_sha256 / tensor_sha256) are format-checked but NOT recomputed here.
// Prefix lengths are validated against the true file size BEFORE any allocation.

#include "armature/format.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace armature::format {

namespace {

using simdjson::dom::element;
using simdjson::dom::element_type;
using ET = element_type;

Status fq_error(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "fitq: " + msg);
}

constexpr bool is_pow2(uint64_t x) noexcept { return x > 0 && (x & (x - 1)) == 0; }

bool mul_u64(uint64_t a, uint64_t b, uint64_t* r) noexcept {
    if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b) return false;
    *r = a * b;
    return true;
}

constexpr uint64_t ceil_div32(uint64_t n) noexcept { return n / 32 + ((n % 32) != 0 ? 1 : 0); }

bool is_hex64(std::string_view s) noexcept {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool valid_source_filename(std::string_view n) noexcept {
    if (n.empty() || n == "." || n == "..") return false;
    if (n.size() >= 5 && n.substr(n.size() - 5) == ".fitq") return false;
    for (char c : n) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

uint32_t exact_elem_size(std::string_view dt) noexcept {
    const SafetensorsDType s = parse_safetensors_dtype(dt);  // FITQ exact dtypes share safetensors spellings
    return static_cast<uint32_t>(safetensors_dtype_size(s));
}

// ---- typed simdjson accessors (never throw) -------------------------------------------------
bool as_string(const element& e, std::string* out) {
    std::string_view sv;
    if (e.get_string().get(sv) != simdjson::SUCCESS) return false;
    out->assign(sv);
    return true;
}
bool as_i64(const element& e, int64_t* out) {
    return e.type() == ET::INT64 && e.get_int64().get(*out) == simdjson::SUCCESS;
}
bool as_u64(const element& e, uint64_t* out) {  // non-negative integers only
    return (e.type() == ET::INT64 || e.type() == ET::UINT64) && e.get_uint64().get(*out) == simdjson::SUCCESS;
}
bool as_real(const element& e, double* out) {
    return e.type() == ET::DOUBLE && e.get_double().get(*out) == simdjson::SUCCESS;
}
bool find_key(const simdjson::dom::object& o, std::string_view key, element* out) {
    return o.at_key(key).get(*out) == simdjson::SUCCESS;
}

// Rejects duplicate keys in an object (DOM keeps them all). Returns false on duplicate.
bool keys_unique(const simdjson::dom::object& o) {
    std::unordered_set<std::string_view> seen;
    seen.reserve(o.size() * 2 + 1);
    for (auto f : o) {
        if (!seen.insert(f.key).second) return false;
    }
    return true;
}

// Recursive duplicate-key rejection over the WHOLE document (meta.model, meta.names, meta.drafter,
// meta.tensor_sha256, tensors.*, ...), bounded to the same nesting depth as the magneto reference reader.
constexpr int kMaxJsonDepth = 128;

enum class DeepCheck { Ok, Duplicate, TooDeep };

DeepCheck deep_check(const element& e, int depth, std::string* dup_key) {
    if (depth > kMaxJsonDepth) return DeepCheck::TooDeep;
    if (e.type() == ET::OBJECT) {
        simdjson::dom::object o;
        if (e.get_object().get(o) != simdjson::SUCCESS) return DeepCheck::Ok;
        std::unordered_set<std::string_view> seen;
        seen.reserve(o.size() * 2 + 1);
        for (auto f : o) {
            if (!seen.insert(f.key).second) {
                dup_key->assign(f.key);
                return DeepCheck::Duplicate;
            }
            const DeepCheck r = deep_check(f.value, depth + 1, dup_key);
            if (r != DeepCheck::Ok) return r;
        }
    } else if (e.type() == ET::ARRAY) {
        simdjson::dom::array a;
        if (e.get_array().get(a) != simdjson::SUCCESS) return DeepCheck::Ok;
        for (auto x : a) {
            const DeepCheck r = deep_check(x, depth + 1, dup_key);
            if (r != DeepCheck::Ok) return r;
        }
    }
    return DeepCheck::Ok;
}

// ---- raw JSON span scanner (string / escape / bracket aware; scans only, never validates) -----------
size_t json_skip_ws(std::string_view t, size_t i) noexcept {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\r' || t[i] == '\n')) ++i;
    return i;
}

// `i` at the opening quote; returns the index one past the closing quote (npos on truncation).
size_t json_skip_string(std::string_view t, size_t i) noexcept {
    for (++i; i < t.size(); ++i) {
        if (t[i] == '\\') ++i;
        else if (t[i] == '"') return i + 1;
    }
    return std::string_view::npos;
}

// `i` at the first byte of a value; returns the index one past it (npos on truncation).
size_t json_skip_value(std::string_view t, size_t i) noexcept {
    if (i >= t.size()) return std::string_view::npos;
    if (t[i] == '"') return json_skip_string(t, i);
    if (t[i] == '{' || t[i] == '[') {
        size_t depth = 0;
        while (i < t.size()) {
            const char c = t[i];
            if (c == '"') {
                i = json_skip_string(t, i);
                if (i == std::string_view::npos) return i;
                continue;
            }
            if (c == '{' || c == '[') ++depth;
            if ((c == '}' || c == ']') && --depth == 0) return i + 1;
            ++i;
        }
        return std::string_view::npos;
    }
    // number / true / false / null (an empty scalar, e.g. `{"a":}`, is malformed)
    const size_t begin = i;
    while (i < t.size() && t[i] != ',' && t[i] != '}' && t[i] != ']' && t[i] != ' ' && t[i] != '\t' &&
           t[i] != '\r' && t[i] != '\n') {
        ++i;
    }
    return i == begin ? std::string_view::npos : i;
}

int hex_digit(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Matches the UTF-8 encoding of `cp` against key[*pos..], advancing *pos. Allocation-free.
bool match_utf8(uint32_t cp, std::string_view key, size_t* pos) noexcept {
    char   buf[4];
    size_t n = 0;
    if (cp <= 0x7F) {
        buf[n++] = static_cast<char>(cp);
    } else if (cp <= 0x7FF) {
        buf[n++] = static_cast<char>(0xC0 | (cp >> 6));
        buf[n++] = static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp <= 0xFFFF) {
        buf[n++] = static_cast<char>(0xE0 | (cp >> 12));
        buf[n++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        buf[n++] = static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        buf[n++] = static_cast<char>(0xF0 | (cp >> 18));
        buf[n++] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        buf[n++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        buf[n++] = static_cast<char>(0x80 | (cp & 0x3F));
    }
    if (*pos + n > key.size() || key.compare(*pos, n, std::string_view(buf, n)) != 0) return false;
    *pos += n;
    return true;
}

bool read_hex4(std::string_view s, size_t p, uint32_t* v) noexcept {
    if (p + 4 > s.size()) return false;
    uint32_t r = 0;
    for (size_t i = 0; i < 4; ++i) {
        const int d = hex_digit(s[p + i]);
        if (d < 0) return false;
        r = (r << 4) | static_cast<uint32_t>(d);
    }
    *v = r;
    return true;
}

// Raw (still escaped) key text vs the logical key. Fast path when no escapes are present.
bool raw_key_equals(std::string_view raw, std::string_view key) noexcept {
    if (raw.find('\\') == std::string_view::npos) return raw == key;
    size_t k = 0;  // cursor into `key`: decoded bytes are compared as they are produced
    auto   lit = [&](char c) { return k < key.size() && key[k++] == c; };
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] != '\\') {
            if (!lit(raw[i])) return false;
            continue;
        }
        if (++i >= raw.size()) return false;
        switch (raw[i]) {
            case '"':  if (!lit('"')) return false; break;
            case '\\': if (!lit('\\')) return false; break;
            case '/':  if (!lit('/')) return false; break;
            case 'b':  if (!lit('\b')) return false; break;
            case 'f':  if (!lit('\f')) return false; break;
            case 'n':  if (!lit('\n')) return false; break;
            case 'r':  if (!lit('\r')) return false; break;
            case 't':  if (!lit('\t')) return false; break;
            case 'u': {
                uint32_t cp = 0;
                if (!read_hex4(raw, i + 1, &cp)) return false;
                i += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    uint32_t lo = 0;
                    if (i + 2 >= raw.size() || raw[i + 1] != '\\' || raw[i + 2] != 'u' ||
                        !read_hex4(raw, i + 3, &lo) || lo < 0xDC00 || lo > 0xDFFF) {
                        return false;
                    }
                    i += 6;
                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    return false;
                }
                if (!match_utf8(cp, key, &k)) return false;
                break;
            }
            default: return false;
        }
    }
    return k == key.size();
}

// Parses one tensor record. Forward-compat deviations mark the record unknown (§11.1); malformed known
// records are hard errors.
Status parse_record(const std::string& name, const element& jrec_el, const FitqParseOptions& opts, FitqRecord* rec) {
    auto bad = [&](const std::string& msg) { return fq_error("'" + name + "': " + msg); };
    simdjson::dom::object jrec;
    if (jrec_el.get_object().get(jrec) != simdjson::SUCCESS) return bad("record is not an object");
    if (!keys_unique(jrec)) return bad("duplicate record key");
    rec->name = name;

    element jk, jl, jr, js, jp;
    int64_t layer = 0;
    simdjson::dom::array  shape_arr;
    simdjson::dom::object parts_obj;
    if (!find_key(jrec, "kind", &jk) || !as_string(jk, &rec->kind_raw) || !find_key(jrec, "layer", &jl) ||
        !as_i64(jl, &layer) || !find_key(jrec, "role", &jr) || !as_string(jr, &rec->role) ||
        !find_key(jrec, "shape", &js) || js.get_array().get(shape_arr) != simdjson::SUCCESS ||
        !find_key(jrec, "parts", &jp) || jp.get_object().get(parts_obj) != simdjson::SUCCESS ||
        parts_obj.size() == 0) {
        return bad("malformed common keys (kind, layer, role, shape, parts)");
    }
    if (layer < std::numeric_limits<int32_t>::min() || layer > std::numeric_limits<int32_t>::max()) {
        return bad("layer out of int32 range");
    }
    rec->layer = static_cast<int32_t>(layer);
    for (auto d : shape_arr) {
        uint64_t v = 0;
        if (!as_u64(d, &v)) return bad("invalid shape entry");
        rec->shape.push_back(v);
    }
    if (!keys_unique(parts_obj)) return bad("duplicate part name");
    for (auto m : parts_obj) {
        simdjson::dom::array span;
        if (m.value.get_array().get(span) != simdjson::SUCCESS || span.size() != 2) {
            return bad("invalid part span '" + std::string(m.key) + "'");
        }
        uint64_t vals[2] = {0, 0};
        size_t   i       = 0;
        for (auto x : span) {
            if (!as_u64(x, &vals[i++])) return bad("invalid part span '" + std::string(m.key) + "'");
        }
        FitqPartRec pr;
        pr.name   = std::string(m.key);
        pr.offset = vals[0];
        pr.nbytes = vals[1];
        if (pr.nbytes == 0) return bad("part '" + pr.name + "' has zero length");
        if ((pr.offset % kFitqPartAlign) != 0) return bad("part '" + pr.name + "' offset is not 64 B aligned");
        if (pr.nbytes > std::numeric_limits<uint64_t>::max() - pr.offset) return bad("part span overflows");
        rec->parts.push_back(std::move(pr));
    }
    std::sort(rec->parts.begin(), rec->parts.end(),
              [](const FitqPartRec& a, const FitqPartRec& b) { return a.name < b.name; });

    auto part_idx = [&](std::string_view pn) -> int32_t {
        for (size_t i = 0; i < rec->parts.size(); ++i) {
            if (rec->parts[i].name == pn) return static_cast<int32_t>(i);
        }
        return -1;
    };
    auto nbytes_of = [&](int32_t i) -> uint64_t { return i < 0 ? 0 : rec->parts[static_cast<size_t>(i)].nbytes; };
    auto mark_unknown = [&](const std::string& why) {
        rec->is_unknown     = true;
        rec->unknown_reason = why;
        rec->kind           = FitqRecordKind::Unknown;
    };
    auto parts_within = [&](std::initializer_list<const char*> allowed) -> bool {
        for (const auto& p : rec->parts) {
            bool ok = false;
            for (const char* a : allowed) ok = ok || (p.name == a);
            if (!ok) {
                mark_unknown("unknown part '" + p.name + "'");
                return false;
            }
        }
        return true;
    };
    auto keys_within = [&](std::initializer_list<const char*> allowed) -> bool {
        for (auto f : jrec) {
            bool ok = false;
            for (const char* a : allowed) ok = ok || (f.key == a);
            if (!ok) {
                mark_unknown("unknown key '" + std::string(f.key) + "'");
                return false;
            }
        }
        return true;
    };
    auto parse_rot = [&]() -> Status {
        element jri, jro, jsi;
        uint64_t ri = 0, ro = 0;
        if (!find_key(jrec, "rot_in", &jri) || !as_u64(jri, &ri) || ri == 0 || !find_key(jrec, "rot_out", &jro) ||
            !as_u64(jro, &ro) || ro == 0 || !find_key(jrec, "sign_in", &jsi) ||
            (jsi.type() != ET::STRING && jsi.type() != ET::NULL_VALUE)) {
            return bad("invalid rot_in / rot_out / sign_in field types");
        }
        if (ri > std::numeric_limits<uint32_t>::max() || ro > std::numeric_limits<uint32_t>::max()) {
            return bad("rot_in / rot_out out of range");
        }
        rec->rot_in  = static_cast<uint32_t>(ri);
        rec->rot_out = static_cast<uint32_t>(ro);
        if (!is_pow2(ri) || (rec->shape[1] % ri) != 0 || !is_pow2(ro) || (rec->shape[0] % ro) != 0) {
            return bad("invalid rot_in / rot_out");
        }
        const bool has_sign = (jsi.type() == ET::STRING);
        rec->has_sign_in    = has_sign;
        if (has_sign) as_string(jsi, &rec->sign_in);
        if ((rec->rot_in > 1) != has_sign) return bad("sign_in / rot_in mismatch");
        if (rec->sign_in.size() >= kNameMax) return bad("sign_in name too long");
        return Status::Ok();
    };
    auto check_out_signs = [&](uint64_t n) -> Status {
        const int32_t os = part_idx("out_signs");
        if (rec->rot_out > 1) {
            if (os < 0 || nbytes_of(os) != 4 * ceil_div32(n)) return bad("out_signs missing or wrong size");
            rec->out_signs = os;
        } else if (os >= 0) {
            return bad("unexpected out_signs when rot_out == 1");
        }
        return Status::Ok();
    };
    auto mat_shape_ok = [&]() {
        return rec->shape.size() == 2 && rec->shape[0] > 0 && rec->shape[1] > 0 && (rec->shape[0] % 16) == 0 &&
               (rec->shape[1] % 16) == 0;
    };

    // effort / unit / centre / L / kS / V of a trellis record (packed, packedrow): types, exact-fp32 unit, and
    // the redundant constants must equal the code table.
    auto parse_trellis_meta = [&](const FitqCodeSpec* sp) -> Status {
        element     je, ju, jce, jL, jkS, jV;
        std::string effort;
        double      ud = 0.0, centre = 0.0;
        int64_t     L = 0, kS = 0, V = 0;
        if (!find_key(jrec, "effort", &je) || !as_string(je, &effort) || !find_key(jrec, "unit", &ju) ||
            !as_real(ju, &ud) || !find_key(jrec, "centre", &jce) || !as_real(jce, &centre) ||
            !find_key(jrec, "L", &jL) || !as_i64(jL, &L) || !find_key(jrec, "kS", &jkS) || !as_i64(jkS, &kS) ||
            !find_key(jrec, "V", &jV) || !as_i64(jV, &V)) {
            return bad("invalid field types");
        }
        const float uf = static_cast<float>(ud);
        if (!std::isfinite(ud) || ud <= 0.0 || static_cast<double>(uf) != ud) {
            return bad("unit must be a finite positive exact fp32");
        }
        if (centre != sp->centre() || L != static_cast<int64_t>(sp->L) || kS != static_cast<int64_t>(sp->kS) ||
            V != static_cast<int64_t>(sp->V)) {
            return bad("redundant code constants mismatch");
        }
        rec->unit   = uf;
        rec->effort = std::move(effort);
        rec->centre = centre;
        rec->L      = sp->L;
        rec->kS     = sp->kS;
        rec->V      = sp->V;
        return Status::Ok();
    };

    const std::string_view kind = rec->kind_raw;
    if (kind == "packed") {
        rec->kind = FitqRecordKind::Packed;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "code", "effort", "unit", "centre", "L", "kS", "V",
                         "rot_in", "rot_out", "sign_in"}) &&
            parts_within({"streams", "s_row", "out_signs"})) {
            element jc;
            if (!find_key(jrec, "code", &jc) || !as_string(jc, &rec->code_raw)) return bad("missing or invalid code");
            rec->code = fitq_code_from_name(rec->code_raw);
            if (rec->code == FitqCode::Unknown) {
                mark_unknown("unknown code type '" + rec->code_raw + "'");
            } else {
                const FitqCodeSpec* sp = fitq_code_spec(rec->code);
                Status              st = parse_trellis_meta(sp);
                if (!st.ok()) return st;
                if (!mat_shape_ok()) return bad("shape must be [N,K], multiples of 16");
                st = parse_rot();
                if (!st.ok()) return st;
                if (opts.enforce_engine_blocks && (rec->rot_in > 4096 || rec->rot_out > 128)) {
                    return bad("block exceeds engine limit (rot_in <= 4096, rot_out <= 128)");
                }
                const uint64_t n = rec->shape[0], k = rec->shape[1];
                const int32_t  si = part_idx("streams"), sr = part_idx("s_row");
                uint64_t       tiles = 0, want_streams = 0;
                if (!mul_u64(n / 16, k / 16, &tiles) ||
                    !mul_u64(tiles, static_cast<uint64_t>(sp->W) * 4ULL, &want_streams)) {
                    return bad("streams size overflows");
                }
                if (si < 0 || nbytes_of(si) != want_streams || sr < 0 || n > std::numeric_limits<uint64_t>::max() / 2 ||
                    nbytes_of(sr) != 2 * n) {
                    return bad("streams / s_row size mismatch");
                }
                rec->primary = si;
                rec->s_row   = sr;
                st           = check_out_signs(n);
                if (!st.ok()) return st;
            }
        }
    } else if (kind == "plain8") {
        rec->kind = FitqRecordKind::Plain8;
        rec->code = FitqCode::Plain8;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "rot_in", "rot_out", "sign_in"}) &&
            parts_within({"u8", "s_row", "out_signs"})) {
            if (!mat_shape_ok()) return bad("shape must be [N,K], multiples of 16");
            Status st = parse_rot();
            if (!st.ok()) return st;
            const uint64_t n = rec->shape[0], k = rec->shape[1];
            const int32_t  u8 = part_idx("u8"), sr = part_idx("s_row");
            uint64_t       nk = 0;
            if (!mul_u64(n, k, &nk) || n > std::numeric_limits<uint64_t>::max() / 2) return bad("size overflows");
            if (u8 < 0 || nbytes_of(u8) != nk || sr < 0 || nbytes_of(sr) != 2 * n) return bad("u8 / s_row size mismatch");
            rec->primary = u8;
            rec->s_row   = sr;
            st           = check_out_signs(n);
            if (!st.ok()) return st;
        }
    } else if (kind == "int8row") {
        rec->kind    = FitqRecordKind::Int8Row;
        rec->code    = FitqCode::Int8Row;
        rec->rot_in  = 0;
        rec->rot_out = 0;
        if (keys_within({"kind", "layer", "role", "shape", "parts"}) && parts_within({"scale", "u8"})) {
            if (rec->shape.size() != 2 || rec->shape[0] == 0 || rec->shape[1] == 0) return bad("shape must be [R, d]");
            const uint64_t r = rec->shape[0], d = rec->shape[1];
            const int32_t  sc = part_idx("scale"), u8 = part_idx("u8");
            uint64_t       rd = 0;
            if (!mul_u64(r, d, &rd) || r > std::numeric_limits<uint64_t>::max() / 2) return bad("size overflows");
            if (sc < 0 || nbytes_of(sc) != 2 * r || u8 < 0 || nbytes_of(u8) != rd) return bad("scale / u8 size mismatch");
            rec->primary = u8;
            rec->s_row   = sc;
        }
    } else if (kind == "packedrow" && opts.accept_packedrow) {
        // P31 row-streamed trellis: shape [R, d] (d % 32 == 0), parts `scale` (fp16 [R]) + `streams`
        // (R rows of fitq_packedrow_stride_words(code, d) u32 words). No rotation fields.
        rec->kind    = FitqRecordKind::PackedRow;
        rec->rot_in  = 0;
        rec->rot_out = 0;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "code", "effort", "unit", "centre", "L", "kS", "V"}) &&
            parts_within({"scale", "streams"})) {
            element jc;
            if (!find_key(jrec, "code", &jc) || !as_string(jc, &rec->code_raw)) return bad("missing or invalid code");
            rec->code = fitq_code_from_name(rec->code_raw);
            if (rec->code == FitqCode::Unknown) {
                mark_unknown("unknown code type '" + rec->code_raw + "'");
            } else {
                const FitqCodeSpec* sp = fitq_code_spec(rec->code);
                Status              st = parse_trellis_meta(sp);
                if (!st.ok()) return st;
                if (rec->shape.size() != 2 || rec->shape[0] == 0 || rec->shape[1] == 0 || (rec->shape[1] % 32) != 0 ||
                    rec->shape[1] > std::numeric_limits<uint32_t>::max()) {
                    return bad("shape must be [R, d] with d % 32 == 0");
                }
                const uint64_t r = rec->shape[0];
                const uint64_t stride = fitq_packedrow_stride_words(*sp, static_cast<uint32_t>(rec->shape[1]));
                uint64_t       row_words = 0, want_streams = 0;
                if (!mul_u64(r, stride, &row_words) || !mul_u64(row_words, 4, &want_streams) ||
                    r > std::numeric_limits<uint64_t>::max() / 2) {
                    return bad("streams size overflows");
                }
                const int32_t sc = part_idx("scale"), si = part_idx("streams");
                if (sc < 0 || nbytes_of(sc) != 2 * r || si < 0 || nbytes_of(si) != want_streams) {
                    return bad("scale / streams size mismatch");
                }
                rec->primary = si;
                rec->s_row   = sc;
            }
        }
    } else if (kind == "exact") {
        rec->kind    = FitqRecordKind::Exact;
        rec->rot_in  = 0;
        rec->rot_out = 0;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "dtype"}) && parts_within({"data"})) {
            element jdt;
            if (!find_key(jrec, "dtype", &jdt) || !as_string(jdt, &rec->exact_dtype)) return bad("missing or invalid dtype");
            rec->exact_elem_bytes = exact_elem_size(rec->exact_dtype);
            if (rec->exact_elem_bytes == 0) {
                mark_unknown("unknown dtype '" + rec->exact_dtype + "'");
            } else {
                uint64_t nelem = 1;
                for (uint64_t d : rec->shape) {
                    if (!mul_u64(nelem, d, &nelem)) return bad("shape overflows");
                }
                uint64_t want = 0;
                if (!mul_u64(nelem, rec->exact_elem_bytes, &want)) return bad("shape overflows");
                const int32_t di = part_idx("data");
                if (di < 0 || nbytes_of(di) != want) return bad("data size mismatch");
                rec->primary = di;
                if (rec->exact_dtype == "BF16") rec->code = FitqCode::Bf16;
                else if (rec->exact_dtype == "I64") rec->code = FitqCode::I64;
            }
        }
    } else if (kind == "signs") {
        rec->kind    = FitqRecordKind::Signs;
        rec->code    = FitqCode::SignBits;
        rec->rot_in  = 0;
        rec->rot_out = 0;
        if (keys_within({"kind", "layer", "role", "shape", "parts", "n", "block"}) && parts_within({"bits"})) {
            element  jn, jb;
            uint64_t n = 0, block = 0;
            if (!find_key(jrec, "n", &jn) || !as_u64(jn, &n) || n == 0 || !find_key(jrec, "block", &jb) ||
                !as_u64(jb, &block) || block == 0 || block > std::numeric_limits<uint32_t>::max()) {
                return bad("invalid n / block");
            }
            if (rec->shape.size() != 1 || rec->shape[0] != n) return bad("shape != [n]");
            rec->signs_n     = n;
            rec->signs_block = static_cast<uint32_t>(block);
            if (!is_pow2(block) || (n % block) != 0) return bad("block must be a power of two dividing n");
            const int32_t bi = part_idx("bits");
            if (bi < 0 || nbytes_of(bi) != 4 * ceil_div32(n)) return bad("bits size mismatch");
            rec->primary = bi;
        }
    } else {
        // Any future kind (and `packedrow` unless FitqParseOptions::accept_packedrow).
        mark_unknown("unsupported kind '" + rec->kind_raw + "'");
    }
    return Status::Ok();
}

} // namespace

const FitqRecord* FitqInfo::find(std::string_view name) const noexcept {
    // `records` is sorted by name.
    auto it = std::lower_bound(records.begin(), records.end(), name,
                               [](const FitqRecord& r, std::string_view n) { return std::string_view(r.name) < n; });
    return (it != records.end() && it->name == name) ? &*it : nullptr;
}

bool find_json_member_span(std::string_view t, size_t obj_begin, std::string_view key, JsonSpan* out) noexcept {
    if (out == nullptr || obj_begin >= t.size() || t[obj_begin] != '{') return false;
    size_t i = json_skip_ws(t, obj_begin + 1);
    while (i < t.size() && t[i] == '"') {
        const size_t key_end = json_skip_string(t, i);
        if (key_end == std::string_view::npos) return false;
        const bool match = raw_key_equals(t.substr(i + 1, key_end - i - 2), key);
        i = json_skip_ws(t, key_end);
        if (i >= t.size() || t[i] != ':') return false;
        const size_t vb = json_skip_ws(t, i + 1);
        const size_t ve = json_skip_value(t, vb);
        if (ve == std::string_view::npos) return false;
        if (match) {
            *out = {vb, ve};
            return true;
        }
        i = json_skip_ws(t, ve);
        if (i < t.size() && t[i] == ',') i = json_skip_ws(t, i + 1);
    }
    return false;
}

Status parse_fitq_prefix(std::span<const uint8_t> bytes, uint64_t file_bytes, uint64_t* header_len) {
    if (header_len == nullptr) return Status::Err(ErrorCode::InvalidArgument, "fitq: null header_len");
    if (file_bytes < 64) return fq_error("file too short (< 64 bytes)");
    if (bytes.size() < kFitqPrefixBytes) {
        return Status::Err(ErrorCode::InvalidArgument, "fitq: buffer shorter than the 16-byte prefix");
    }
    if (std::memcmp(bytes.data(), "FITQ", 4) != 0) return fq_error("bad magic (expected 'FITQ')");
    const uint32_t ver = read_le32(bytes.data() + 4);
    if (ver != 1) return fq_error("unsupported container version " + std::to_string(ver));
    const uint64_t h = read_le64(bytes.data() + 8);
    if (h == 0 || h > kFitqMaxHeaderBytes || ((kFitqPrefixBytes + h) % 64) != 0 || kFitqPrefixBytes + h > file_bytes) {
        return fq_error("invalid header length H=" + std::to_string(h));
    }
    *header_len = h;
    return Status::Ok();
}

Status parse_fitq(std::span<const uint8_t> bytes, uint64_t file_bytes, const FitqParseOptions& opts, FitqInfo* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "fitq: null out");
    uint64_t h  = 0;
    Status   st = parse_fitq_prefix(bytes, file_bytes, &h);
    if (!st.ok()) return st;
    // h <= 128 MiB so `16 + h` cannot overflow.
    if (bytes.size() < kFitqPrefixBytes + h) {
        return Status::Err(ErrorCode::InvalidArgument, "fitq: buffer does not hold prefix + full header");
    }

    const std::string_view raw(reinterpret_cast<const char*>(bytes.data()) + kFitqPrefixBytes, static_cast<size_t>(h));
    size_t json_len = raw.size();
    while (json_len > 0 && raw[json_len - 1] == ' ') --json_len;
    const size_t pad_len = raw.size() - json_len;
    if (json_len == 0 || pad_len >= 64) return fq_error("header padding is not minimal");
    for (size_t i = 0; i < json_len; ++i) {
        const auto c = static_cast<unsigned char>(raw[i]);
        if (c < 0x20u || c > 0x7Eu) return fq_error("non-printable-ASCII byte in header JSON");
    }
    const std::string_view text = raw.substr(0, json_len);

    FitqInfo info;
    info.file_bytes   = file_bytes;
    info.header_bytes = h;
    info.data_start   = kFitqPrefixBytes + h;

    try {
        const simdjson::padded_string json(text.data(), text.size());
        simdjson::dom::parser         parser;
        // FITQ allows arbitrary-precision integers in free-form meta.model.config (magneto's reader keeps them as
        // overflow-flagged ints). Newer simdjson can store them as strings instead of failing the parse; older
        // releases (the pinned FetchContent fallback) have no such option and reject them.
        [](auto& p) {
            if constexpr (requires { p.number_as_string(true); }) p.number_as_string(true);
        }(parser);
        element root_el;
        if (parser.parse(json).get(root_el) != simdjson::SUCCESS) return fq_error("malformed header JSON");
        simdjson::dom::object root;
        if (root_el.get_object().get(root) != simdjson::SUCCESS || root.size() != 4 || !keys_unique(root)) {
            return fq_error("header must be an object with exactly 4 keys (format, version, meta, tensors)");
        }
        element    j_format, j_version, j_meta_el, j_tensors_el;
        std::string format_s;
        int64_t    version = 0;
        simdjson::dom::object meta, tensors;
        if (!find_key(root, "format", &j_format) || !as_string(j_format, &format_s) || format_s != "FITQ") {
            return fq_error("invalid 'format'");
        }
        if (!find_key(root, "version", &j_version) || !as_i64(j_version, &version) || version != 1) {
            return fq_error("invalid 'version'");
        }
        if (!find_key(root, "meta", &j_meta_el) || j_meta_el.get_object().get(meta) != simdjson::SUCCESS) {
            return fq_error("missing 'meta' object");
        }
        if (!find_key(root, "tensors", &j_tensors_el) || j_tensors_el.get_object().get(tensors) != simdjson::SUCCESS) {
            return fq_error("missing 'tensors' object");
        }
        if (!keys_unique(meta) || !keys_unique(tensors)) return fq_error("duplicate object key");
        {   // Every nested object (meta.model[.config], meta.names, meta.drafter[.target], tensors.*, ...).
            std::string dup;
            switch (deep_check(root_el, 0, &dup)) {
                case DeepCheck::Duplicate: return fq_error("duplicate key '" + dup + "' in a nested object");
                case DeepCheck::TooDeep:   return fq_error("header JSON nesting exceeds " + std::to_string(kMaxJsonDepth));
                case DeepCheck::Ok:        break;
            }
        }

        FitqMetaSummary& m = info.meta;
        element          v;
        if (find_key(meta, "snapshot", &v) && v.type() == ET::STRING) as_string(v, &m.snapshot);
        if (find_key(meta, "sizes", &v) || find_key(meta, "stats", &v)) {
            return fq_error("1.0 header must not carry meta.sizes or meta.stats");
        }
        if (find_key(meta, "activation_route", &v) && v.type() == ET::STRING) as_string(v, &m.activation_route);
        if (find_key(meta, "partial", &v)) {
            m.partial = (v.type() != ET::NULL_VALUE);
            if (m.partial && !opts.allow_partial) return fq_error("file is partial (meta.partial != null)");
        }

        element j_tsha_el;
        simdjson::dom::object j_tsha;
        if (!find_key(meta, "tensor_sha256", &j_tsha_el) || j_tsha_el.get_object().get(j_tsha) != simdjson::SUCCESS) {
            return fq_error("missing meta.tensor_sha256");
        }
        if (!keys_unique(j_tsha)) return fq_error("duplicate key in meta.tensor_sha256");
        if (!find_key(meta, "weights_sha256", &v) || !as_string(v, &m.weights_sha256) || !is_hex64(m.weights_sha256)) {
            return fq_error("invalid meta.weights_sha256");
        }
        if (!find_key(meta, "signature", &v) || !as_string(v, &m.signature) || !is_hex64(m.signature)) {
            return fq_error("invalid meta.signature");
        }

        // meta.names: exactly 4 non-empty strings.
        {
            simdjson::dom::object names;
            if (!find_key(meta, "names", &v) || v.get_object().get(names) != simdjson::SUCCESS || names.size() != 4 || !keys_unique(names)) {
                return fq_error("malformed meta.names");
            }
            auto req = [&](const char* k, std::string* dst) -> bool {
                element e;
                return find_key(names, k, &e) && as_string(e, dst) && !dst->empty();
            };
            if (!req("layers", &m.names_layers) || !req("experts", &m.names_experts) ||
                !req("embedding", &m.names_embedding) || !req("head", &m.names_head)) {
                return fq_error("meta.names entries must be non-empty strings");
            }
        }
        {
            simdjson::dom::object jm;
            if (find_key(meta, "model", &v) && v.get_object().get(jm) == simdjson::SUCCESS) {
                element e;
                if (find_key(jm, "model_type", &e) && e.type() == ET::STRING) as_string(e, &m.model_type);
                if (m.model_type.empty()) {
                    simdjson::dom::object cfg;
                    if (find_key(jm, "config", &e) && e.get_object().get(cfg) == simdjson::SUCCESS) {
                        element mt;
                        if (find_key(cfg, "model_type", &mt) && mt.type() == ET::STRING &&
                            as_string(mt, &m.model_type) && !m.model_type.empty()) {
                            m.model_type_from_config = true;
                        }
                    }
                }
                if (find_key(jm, "config_sha256", &e) && e.type() == ET::STRING) as_string(e, &m.model_config_sha256);
            }
        }
        if (find_key(meta, "drafter", &v) && v.type() != ET::NULL_VALUE) {
            simdjson::dom::object jd, jt;
            element               e;
            std::string           mt, cs;
            if (v.get_object().get(jd) != simdjson::SUCCESS) return fq_error("meta.drafter must be an object");
            if (!keys_unique(jd)) return fq_error("duplicate key in meta.drafter");
            if (!find_key(jd, "target", &e) || e.get_object().get(jt) != simdjson::SUCCESS) {
                return fq_error("meta.drafter.target missing");
            }
            if (!keys_unique(jt)) return fq_error("duplicate key in meta.drafter.target");
            if (!find_key(jt, "model_type", &e) || !as_string(e, &mt) || mt.empty()) {
                return fq_error("meta.drafter.target.model_type invalid");
            }
            if (!find_key(jt, "config_sha256", &e) || !as_string(e, &cs) || !is_hex64(cs)) {
                return fq_error("meta.drafter.target.config_sha256 invalid");
            }
            m.has_drafter                  = true;
            m.drafter_target_model_type    = mt;
            m.drafter_target_config_sha256 = cs;
            if (find_key(jt, "weights_sha256", &e) && e.type() != ET::NULL_VALUE) {
                if (!as_string(e, &m.drafter_target_weights_sha256) || !is_hex64(m.drafter_target_weights_sha256)) {
                    return fq_error("meta.drafter.target.weights_sha256 invalid");
                }
            }
            if (find_key(jd, "linear", &e) && e.type() == ET::STRING) as_string(e, &m.drafter_linear);
        }
        if (find_key(meta, "source_files", &v) && v.type() != ET::NULL_VALUE) {
            simdjson::dom::object jsf;
            if (v.get_object().get(jsf) != simdjson::SUCCESS) return fq_error("meta.source_files must be an object");
            if (!keys_unique(jsf)) return fq_error("duplicate key in meta.source_files");
            for (auto f : jsf) {
                if (!valid_source_filename(f.key)) return fq_error("invalid meta.source_files entry '" + std::string(f.key) + "'");
                simdjson::dom::object fo;
                element               jb, jh;
                uint64_t              bytes_v = 0;
                std::string           sha;
                if (f.value.get_object().get(fo) != simdjson::SUCCESS || fo.size() != 2 || !keys_unique(fo) || !find_key(fo, "bytes", &jb) ||
                    !as_u64(jb, &bytes_v) || !find_key(fo, "sha256", &jh) || !as_string(jh, &sha) || !is_hex64(sha)) {
                    return fq_error("invalid meta.source_files['" + std::string(f.key) + "']");
                }
                m.source_files.emplace_back(f.key);
                m.source_file_entries.push_back({std::string(f.key), bytes_v, std::move(sha)});
            }
        }

        // tensor_sha256 <-> tensors 1:1
        if (j_tsha.size() != tensors.size()) return fq_error("meta.tensor_sha256 key count != tensors");
        std::unordered_map<std::string_view, element> tsha;
        tsha.reserve(j_tsha.size() * 2 + 1);
        for (auto e : j_tsha) {
            std::string s;
            if (!as_string(e.value, &s) || !is_hex64(s)) return fq_error("invalid tensor_sha256 for '" + std::string(e.key) + "'");
            tsha.emplace(e.key, e.value);
        }

        info.records.reserve(tensors.size());
        for (auto e : tensors) {
            auto it = tsha.find(e.key);
            if (it == tsha.end()) return fq_error("tensors contains '" + std::string(e.key) + "' without tensor_sha256");
            FitqRecord rec;
            st = parse_record(std::string(e.key), e.value, opts, &rec);
            if (!st.ok()) return st;
            as_string(it->second, &rec.tensor_sha256);
            info.records.push_back(std::move(rec));
        }
    } catch (const std::bad_alloc&) {
        return Status::Err(ErrorCode::OutOfMemory, "fitq: out of memory parsing header");
    }

    // Raw byte spans for weights_sha256 / signature (the DOM above already proved the text well-formed).
    {
        const size_t root_begin = json_skip_ws(text, 0);
        JsonSpan     meta_s, tensors_s, tsha_s, wsha_s, sig_s;
        if (!find_json_member_span(text, root_begin, "meta", &meta_s) ||
            !find_json_member_span(text, root_begin, "tensors", &tensors_s) ||
            !find_json_member_span(text, meta_s.begin, "tensor_sha256", &tsha_s) ||
            !find_json_member_span(text, meta_s.begin, "weights_sha256", &wsha_s) ||
            !find_json_member_span(text, meta_s.begin, "signature", &sig_s)) {
            return fq_error("cannot locate meta / tensors / tensor_sha256 / weights_sha256 / signature spans");
        }
        // The two hex values must be plain 64-digit strings (no escapes): span = quote + 64 + quote.
        if (wsha_s.size() != 66 || sig_s.size() != 66) {
            return fq_error("meta.weights_sha256 / meta.signature must be unescaped 64-digit strings");
        }
        // Signature rule shared by every consumer: the exact 13-byte text `"signature":"` occurs exactly once and
        // the 64 digits that follow it are the ones meta.signature names.
        {
            const std::string_view marker = "\"signature\":\"";
            const size_t           first  = text.find(marker);
            if (first == std::string_view::npos || text.find(marker, first + 1) != std::string_view::npos ||
                first + marker.size() != sig_s.begin + 1) {
                return fq_error("header must contain \"signature\":\" exactly once, at meta.signature");
            }
        }
        auto absolute = [](JsonSpan s, uint64_t shrink) {
            return JsonSpan{kFitqPrefixBytes + s.begin + shrink, kFitqPrefixBytes + s.end - shrink};
        };
        info.raw.json_text          = {kFitqPrefixBytes, kFitqPrefixBytes + text.size()};
        info.raw.meta_json          = absolute(meta_s, 0);
        info.raw.tensors_json       = absolute(tensors_s, 0);
        info.raw.tensor_sha256_json = absolute(tsha_s, 0);
        info.raw.weights_sha256_hex = absolute(wsha_s, 1);
        info.raw.signature_hex      = absolute(sig_s, 1);
    }

    std::sort(info.records.begin(), info.records.end(),
              [](const FitqRecord& a, const FitqRecord& b) { return a.name < b.name; });

    // Canonical layout (FORMAT.md §3.3): part offsets are exactly align64(previous end), in (record, part) name order.
    if (opts.strict_layout) {
        uint64_t expected = 0, last_end = 0;
        for (const auto& rec : info.records) {
            for (const auto& p : rec.parts) {
                if (p.offset != expected) {
                    return fq_error("part '" + rec.name + "." + p.name + "' offset " + std::to_string(p.offset) +
                                    " != expected " + std::to_string(expected));
                }
                if (p.offset > last_end) info.gaps.push_back({last_end, p.offset});  // [begin, end) of the zero gap
                last_end = p.offset + p.nbytes;  // cannot overflow: checked per part
                if (last_end > std::numeric_limits<uint64_t>::max() - (kFitqPartAlign - 1)) {
                    return fq_error("part layout overflows");
                }
                expected = (last_end + kFitqPartAlign - 1) / kFitqPartAlign * kFitqPartAlign;
            }
        }
    }

    // Layout: every part within the file, non-overlapping unless tolerated, exact file size.
    struct SpanRef {
        uint64_t off, len;
        size_t   rec;
    };
    std::vector<SpanRef> spans;
    for (size_t i = 0; i < info.records.size(); ++i) {
        for (const auto& p : info.records[i].parts) spans.push_back({p.offset, p.nbytes, i});
    }
    std::sort(spans.begin(), spans.end(), [](const SpanRef& a, const SpanRef& b) {
        return a.off < b.off || (a.off == b.off && a.len < b.len);
    });
    uint64_t max_end = 0;
    for (const auto& s : spans) {
        if ((!opts.allow_overlap || opts.strict_layout) && s.off < max_end) {
            return fq_error("overlapping parts (second part belongs to '" + info.records[s.rec].name + "')");
        }
        max_end = std::max(max_end, s.off + s.len);  // off + len cannot overflow: checked per part
    }
    info.payload_end = max_end;
    if (max_end > file_bytes - info.data_start || info.data_start + max_end != file_bytes) {
        return fq_error("file size " + std::to_string(file_bytes) + " != expected " +
                        std::to_string(info.data_start) + " + " + std::to_string(max_end));
    }

    // sign_in cross-record checks.
    for (const auto& rec : info.records) {
        if (rec.is_unknown || (rec.kind != FitqRecordKind::Packed && rec.kind != FitqRecordKind::Plain8) ||
            rec.rot_in <= 1) {
            continue;
        }
        const FitqRecord* sr = info.find(rec.sign_in);
        if (sr == nullptr || sr->kind != FitqRecordKind::Signs) {
            return fq_error("'" + rec.name + "': sign_in '" + rec.sign_in + "' does not name a signs record");
        }
        if (sr->signs_n != rec.shape[1] || sr->signs_block != rec.rot_in) {
            return fq_error("'" + rec.name + "': sign_in '" + rec.sign_in + "' (n, block) mismatch");
        }
    }

    *out = std::move(info);
    return Status::Ok();
}

} // namespace armature::format
