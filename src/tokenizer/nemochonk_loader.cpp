// src/tokenizer/nemochonk_loader.cpp — Mistral Tekken (v15) pre-tokenizer, byte-level BPE (tiktoken semantics),
// and `tekken.json` loader (`tokenizers::kHfBpeNemoChonk`).
//
// `tekken.json` id layout (mistral_common `Tekkenizer`; v15: 1000 specials + 261144 base = 262144):
//   ids [0, num_special)                 special/control tokens (`special_tokens[].rank` == id; gaps filled with
//                                        "<SPECIAL_{id}>").
//   ids [num_special, vocab_size)        BPE rank r -> id r + num_special (`vocab[]` truncated to
//                                        vocab_size - num_special ranks).

#include "nemochonk_specials.hpp"
#include "tokenizer_internal.hpp"
#include "unicode_tables.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace armature {
namespace {

namespace nk = nemochonk_tok;

using detail::kCatLetter;
using detail::kCatLowerMark;
using detail::kCatNumber;
using detail::kCatSpace;
using detail::kCatUpperMark;

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

Status fmt_err(const std::string& m) { return Status::Err(ErrorCode::FormatError, "tekken tokenizer: " + m); }
Status tk_err(const std::string& m) { return Status::Err(ErrorCode::FormatError, "tekken.json: " + m); }

struct Cp {
    uint32_t cp;
    uint32_t len;
};

// Decodes one UTF-8 code point at `s[i]`. Invalid / truncated sequences decode as U+FFFD with len 1.
Cp utf8_at(std::string_view s, size_t i) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[i]);
    if (b0 < 0x80) return {b0, 1};
    uint32_t n = 0, cp = 0;
    if ((b0 & 0xE0) == 0xC0) { n = 2; cp = b0 & 0x1F; }
    else if ((b0 & 0xF0) == 0xE0) { n = 3; cp = b0 & 0x0F; }
    else if ((b0 & 0xF8) == 0xF0) { n = 4; cp = b0 & 0x07; }
    else return {0xFFFD, 1};
    if (i + n > s.size()) return {0xFFFD, 1};
    for (uint32_t k = 1; k < n; ++k) {
        const uint8_t b = static_cast<uint8_t>(s[i + k]);
        if ((b & 0xC0) != 0x80) return {0xFFFD, 1};
        cp = (cp << 6) | (b & 0x3F);
    }
    if ((n == 2 && cp < 0x80) ||
        (n == 3 && cp < 0x800) ||
        (n == 4 && cp < 0x10000) ||
        (cp >= 0xD800 && cp <= 0xDFFF) ||
        cp > 0x10FFFF) {
        return {0xFFFD, 1};
    }
    return {cp, n};
}

inline uint8_t cat(uint32_t cp) noexcept { return detail::unicode_category(cp); }

// End offset of the pre-token starting at `pos` (> pos for pos < s.size()). Branches of `kTekkenPattern`:
//   1. [^\r\n\p{L}\p{N}]? U* L+      U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], L = [\p{Ll}\p{Lm}\p{Lo}\p{M}]
//   2. [^\r\n\p{L}\p{N}]? U+ L*
//   3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}   (digit groups aligned from the right)
//   4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5. \s*[\r\n]+   6. \s+(?!\S)   7. \s+
size_t next_pretoken_end(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos >= n) return pos;
    const Cp      c0     = utf8_at(s, pos);
    const uint8_t cat0   = cat(c0.cp);
    const bool    prefix = c0.cp != '\r' && c0.cp != '\n' && (cat0 & (kCatLetter | kCatNumber)) == 0;

    // Branch 1 body (U* L+) at `p`; 0 = no match.
    auto body1 = [&](size_t p) -> size_t {
        if (p >= n) return 0;
        size_t cur = p, last_l_end = 0;
        while (cur < n) {
            const Cp      c  = utf8_at(s, cur);
            const uint8_t ct = cat(c.cp);
            if ((ct & kCatUpperMark) == 0) break;
            cur += c.len;
            if ((ct & kCatLowerMark) != 0) last_l_end = cur;
        }
        const size_t u_end = cur;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatLowerMark) == 0) break;
            cur += c.len;
        }
        if (cur > u_end) return cur;
        return last_l_end;
    };
    if (prefix) {
        if (size_t e = body1(pos + c0.len); e > 0) return e;
    }
    if (size_t e = body1(pos); e > 0) return e;

    // Branch 2 body (U+ L*) at `p`.
    auto body2 = [&](size_t p) -> size_t {
        if (p >= n) return 0;
        size_t cur = p;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatUpperMark) == 0) break;
            cur += c.len;
        }
        if (cur == p) return 0;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatLowerMark) == 0) break;
            cur += c.len;
        }
        return cur;
    };
    if (prefix) {
        if (size_t e = body2(pos + c0.len); e > 0) return e;
    }
    if (size_t e = body2(pos); e > 0) return e;

    // Branch 3: `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` — right-aligned 3-digit groups.
    if ((cat0 & kCatNumber) != 0) {
        size_t   ends[3] = {pos + c0.len, 0, 0};
        uint64_t run     = 1;
        size_t   cur     = pos + c0.len;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & kCatNumber) == 0) break;
            cur += c.len;
            if (run < 3) ends[run] = cur;
            ++run;
        }
        const uint64_t k = (run % 3 == 0) ? 3 : run % 3;
        return ends[k - 1];
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
        const size_t p   = (c0.cp == ' ') ? pos + 1 : pos;
        size_t       cur = p;
        while (cur < n) {
            const Cp c = utf8_at(s, cur);
            if ((cat(c.cp) & (kCatSpace | kCatLetter | kCatNumber)) != 0) break;
            cur += c.len;
        }
        if (cur > p) {
            while (cur < n && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) ++cur;
            return cur;
        }
    }

    // Branches 5..7 start with whitespace: [pos, ws_end) is the maximal \s run.
    size_t ws_end = pos, last_nl_end = 0, last_start = pos;
    while (ws_end < n) {
        const Cp c = utf8_at(s, ws_end);
        if ((cat(c.cp) & kCatSpace) == 0) break;
        last_start = ws_end;
        ws_end += c.len;
        if (c.cp == '\r' || c.cp == '\n') last_nl_end = ws_end;
    }
    if (ws_end == pos) return pos + c0.len;
    if (last_nl_end != 0) return last_nl_end;
    if (ws_end == n) return ws_end;
    if (last_start > pos) return last_start;
    return ws_end;
}

std::string special_filler(uint32_t id) { return "<SPECIAL_" + std::to_string(id) + ">"; }

bool b64_decode(std::string_view in, std::string* out) {
    static const auto table = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[static_cast<uint8_t>(a[i])] = static_cast<int8_t>(i);
        return t;
    }();
    out->clear();
    uint32_t acc     = 0;
    int      bits    = 0;
    bool     saw_pad = false;
    for (char ch : in) {
        if (ch == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) return false;
        const int8_t v = table[static_cast<uint8_t>(ch)];
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out->push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return true;
}

bool num_of(simdjson::dom::element e, double* out) noexcept {
    if (e.is_int64()) {
        int64_t v = 0;
        if (e.get(v) == simdjson::SUCCESS) {
            *out = static_cast<double>(v);
            return true;
        }
    } else if (e.is_uint64()) {
        uint64_t v = 0;
        if (e.get(v) == simdjson::SUCCESS) {
            *out = static_cast<double>(v);
            return true;
        }
    } else if (e.is_double()) {
        double v = 0.0;
        if (e.get(v) == simdjson::SUCCESS && std::isfinite(v)) {
            *out = v;
            return true;
        }
    }
    return false;
}

struct TekkenParts {
    std::vector<std::string> bpe_tokens;
    std::vector<std::string> special_tokens;
    uint32_t                 num_special_tokens = 0;
    uint32_t                 vocab_size         = 0;
    std::string              pattern;
    std::string              version;
};

class TekkenTokenizer final : public Tokenizer, public detail::VocabFastView {
public:
    static Status from_parts(TekkenParts parts, std::unique_ptr<Tokenizer>* out) {
        if (!out) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out");
        if (!parts.pattern.empty() && parts.pattern != nk::kTekkenPattern) {
            return fmt_err("unsupported pre-tokenizer pattern '" + parts.pattern + "'");
        }
        const uint32_t ns = parts.num_special_tokens;
        if (ns == 0) return fmt_err("num_special_tokens must be > 0");
        if (parts.special_tokens.size() > ns) return fmt_err("more special tokens than num_special_tokens");

        constexpr uint64_t kMaxSafeVocabSize = 1u << 22; // 4M guard against corrupt ids / OOM
        const uint64_t vs64 = parts.vocab_size != 0
                                  ? static_cast<uint64_t>(parts.vocab_size)
                                  : static_cast<uint64_t>(ns) + parts.bpe_tokens.size();
        if (vs64 > kMaxSafeVocabSize) {
            return fmt_err("vocab_size out of bounds");
        }
        const uint32_t vs = static_cast<uint32_t>(vs64);
        if (vs <= ns) return fmt_err("vocab_size must exceed num_special_tokens");
        if (static_cast<uint64_t>(vs - ns) > parts.bpe_tokens.size()) {
            return fmt_err("vocab_size " + std::to_string(vs) + " needs " + std::to_string(vs - ns) +
                           " BPE ranks, have " + std::to_string(parts.bpe_tokens.size()));
        }
        parts.bpe_tokens.resize(vs - ns);

        auto t = std::unique_ptr<TekkenTokenizer>(new TekkenTokenizer());
        t->num_special_ = ns;
        t->vocab_size_  = vs;
        t->version_     = std::move(parts.version);

        t->ranks_.reserve(parts.bpe_tokens.size());
        for (size_t r = 0; r < parts.bpe_tokens.size(); ++r) {
            if (parts.bpe_tokens[r].empty()) return fmt_err("empty token bytes at rank " + std::to_string(r));
            if (!t->ranks_.emplace(parts.bpe_tokens[r], static_cast<int32_t>(r)).second) {
                return fmt_err("duplicate token bytes at rank " + std::to_string(r));
            }
        }
        t->id_to_bytes_ = std::move(parts.bpe_tokens);

        t->specials_ = std::move(parts.special_tokens);
        for (uint32_t id = 0; id < ns; ++id) {
            if (id >= t->specials_.size()) t->specials_.push_back(special_filler(id));
            else if (t->specials_[id].empty()) t->specials_[id] = special_filler(id);
        }
        for (uint32_t id = 0; id < ns; ++id) {
            if (!t->special_by_text_.emplace(t->specials_[id], static_cast<int32_t>(id)).second) {
                return fmt_err("duplicate special token '" + t->specials_[id] + "'");
            }
            t->specials_by_first_byte_[static_cast<uint8_t>(t->specials_[id][0])].push_back(static_cast<int32_t>(id));
        }
        for (auto& v : t->specials_by_first_byte_) {
            std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
                const std::string& x = t->specials_[static_cast<size_t>(a)];
                const std::string& y = t->specials_[static_cast<size_t>(b)];
                return x.size() > y.size() || (x.size() == y.size() && x < y);
            });
        }

        const std::pair<int32_t, const char*> fixed[] = {
            {nk::kTokUnk, "<unk>"},
            {nk::kTokBos, "<s>"},
            {nk::kTokEos, "</s>"},
            {nk::kTokInst, "[INST]"},
            {nk::kTokInstEnd, "[/INST]"},
            {nk::kTokAvailableTools, "[AVAILABLE_TOOLS]"},
            {nk::kTokAvailableToolsEnd, "[/AVAILABLE_TOOLS]"},
            {nk::kTokToolResults, "[TOOL_RESULTS]"},
            {nk::kTokToolResultsEnd, "[/TOOL_RESULTS]"},
            {nk::kTokToolCalls, "[TOOL_CALLS]"},
            {nk::kTokImg, "[IMG]"},
            {nk::kTokPad, "<pad>"},
            {nk::kTokSystemPrompt, "[SYSTEM_PROMPT]"},
            {nk::kTokSystemPromptEnd, "[/SYSTEM_PROMPT]"},
        };
        for (const auto& [id, s] : fixed) {
            const bool mandatory = id <= nk::kTokInstEnd;
            if (static_cast<uint32_t>(id) >= ns) {
                if (mandatory) return fmt_err(std::string("num_special_tokens too small for '") + s + "'");
                continue;
            }
            if (t->specials_[static_cast<size_t>(id)] != s) {
                return fmt_err(std::string("special id ") + std::to_string(id) + " must be '" + s + "', got '" +
                               t->specials_[static_cast<size_t>(id)] + "'");
            }
        }

        const nk::ControlIds cids = nk::resolve_control_ids(*t);
        t->unk_id_                       = cids.unk;
        t->special_ids_.bos              = cids.bos;
        t->special_ids_.eos              = cids.eos;
        t->special_ids_.pad              = cids.pad >= 0 ? cids.pad : cids.eos;
        t->special_ids_.think_begin      = cids.think;
        t->special_ids_.think_end        = cids.think_end;
        t->special_ids_.tool_call_begin  = cids.tool_calls;
        t->special_ids_.tool_call_end    = -1;
        if (cids.eos >= 0) {
            t->special_ids_.stop_ids.push_back(cids.eos);
            t->grammar_terminators_.push_back(cids.eos);
        }
        for (int32_t tid : {cids.bos, cids.eos, cids.inst, cids.inst_end,
                            cids.system_prompt, cids.system_prompt_end,
                            cids.tool_results, cids.tool_results_end}) {
            if (tid >= 0) t->special_ids_.turn_boundary_ids.push_back(tid);
        }

        *out = std::move(t);
        return Status::Ok();
    }

    // ---- Tokenizer ----
    std::string            kind() const override { return std::string(tokenizers::kHfBpeNemoChonk); }
    uint32_t               vocab_size_real() const noexcept override { return vocab_size_; }
    const SpecialTokenIds& special_ids() const noexcept override { return special_ids_; }
    int32_t                eos_token_id() const noexcept override { return special_ids_.eos; }
    int32_t                pad_token_id() const noexcept override { return special_ids_.pad; }

    Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override {
        if (!out_ids) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out_ids");
        out_ids->clear();
        if (!allow_special) {
            encode_ordinary(text, out_ids);
            return Status::Ok();
        }
        size_t start = 0, i = 0;
        while (i < text.size()) {
            int32_t hit = -1;
            for (int32_t id : specials_by_first_byte_[static_cast<uint8_t>(text[i])]) {
                const std::string& sp = specials_[static_cast<size_t>(id)];
                if (text.compare(i, sp.size(), sp) == 0) {
                    hit = id;
                    break;
                }
            }
            if (hit >= 0) {
                encode_ordinary(text.substr(start, i - start), out_ids);
                out_ids->push_back(hit);
                i += specials_[static_cast<size_t>(hit)].size();
                start = i;
                continue;
            }
            ++i;
        }
        encode_ordinary(text.substr(start), out_ids);
        return Status::Ok();
    }

    std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const override {
        std::string s;
        if (!ids) return s;
        for (size_t i = 0; i < count; ++i) {
            const int32_t id = ids[i];
            if (skip_special && is_special_token(id)) continue;
            s.append(raw_token_bytes(id));
        }
        return s;
    }

    std::string token_piece(int32_t token_id) const override {
        return std::string(raw_token_bytes(token_id));
    }

    std::optional<int32_t> special_token_id(std::string_view literal) const override {
        auto it = special_by_text_.find(literal);
        if (it == special_by_text_.end()) return std::nullopt;
        return it->second;
    }

    // ---- detail::VocabFastView ----
    uint32_t num_bpe_tokens() const noexcept override {
        return static_cast<uint32_t>(id_to_bytes_.size());
    }

    std::string_view raw_token_bytes(int32_t id) const noexcept override {
        if (id < 0) return {};
        if (static_cast<uint32_t>(id) < num_special_) {
            return specials_[static_cast<size_t>(id)];
        }
        const size_t r = static_cast<size_t>(id) - num_special_;
        return r < id_to_bytes_.size() ? std::string_view(id_to_bytes_[r]) : std::string_view();
    }

    bool is_special_token(int32_t id) const noexcept override {
        return id >= 0 && static_cast<uint32_t>(id) < num_special_;
    }

    std::span<const int32_t> grammar_terminator_ids() const noexcept override {
        return grammar_terminators_;
    }

private:
    TekkenTokenizer() = default;

    int32_t rank_of(std::string_view bytes) const noexcept {
        auto it = ranks_.find(bytes);
        return it == ranks_.end() ? INT32_MAX : it->second;
    }

    void bpe_piece(std::string_view piece, std::vector<int32_t>* out) const {
        if (piece.empty()) return;
        const int32_t off = static_cast<int32_t>(num_special_);
        if (const int32_t r = rank_of(piece); r != INT32_MAX) {
            out->push_back(r + off);
            return;
        }
        if (piece.size() == 1) {
            out->push_back(unk_id_ >= 0 ? unk_id_ : 0);
            return;
        }
        if (piece.size() > 128) {
            bpe_piece_large(piece, out);
            return;
        }
        std::vector<size_t> bounds(piece.size() + 1);
        for (size_t i = 0; i <= piece.size(); ++i) bounds[i] = i;
        while (bounds.size() > 2) {
            int32_t best = INT32_MAX;
            size_t  bi   = 0;
            for (size_t i = 0; i + 2 < bounds.size(); ++i) {
                const int32_t r = rank_of(piece.substr(bounds[i], bounds[i + 2] - bounds[i]));
                if (r < best) {
                    best = r;
                    bi = i;
                }
            }
            if (best == INT32_MAX) break;
            bounds.erase(bounds.begin() + static_cast<std::ptrdiff_t>(bi) + 1);
        }
        for (size_t i = 0; i + 1 < bounds.size(); ++i) {
            const int32_t r = rank_of(piece.substr(bounds[i], bounds[i + 1] - bounds[i]));
            out->push_back(r == INT32_MAX ? (unk_id_ >= 0 ? unk_id_ : 0) : r + off);
        }
    }

    // O(L log L) doubly-linked list + min-heap BPE matching leftmost-min-rank tie-breaking.
    void bpe_piece_large(std::string_view piece, std::vector<int32_t>* out) const {
        const size_t  n       = piece.size();
        const int32_t off     = static_cast<int32_t>(num_special_);
        constexpr size_t kNil = static_cast<size_t>(-1);
        struct Node {
            size_t start = 0;
            size_t end   = 0;
            size_t prev  = kNil;
            size_t next  = kNil;
            bool   alive = true;
        };
        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = {i, i + 1, i > 0 ? i - 1 : kNil, i + 1 < n ? i + 1 : kNil, true};
        }
        struct Cand {
            int32_t rank;
            size_t  left_start;
            size_t  left_idx;
            size_t  right_idx;
            size_t  merged_end;
            bool operator>(const Cand& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return left_start > o.left_start;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto push_pair = [&](size_t li, size_t ri) {
            if (li == kNil || ri == kNil) return;
            const size_t  st = nodes[li].start;
            const size_t  en = nodes[ri].end;
            const int32_t r  = rank_of(piece.substr(st, en - st));
            if (r != INT32_MAX) {
                pq.push({r, st, li, ri, en});
            }
        };
        for (size_t i = 0; i + 1 < n; ++i) {
            push_pair(i, i + 1);
        }
        while (!pq.empty()) {
            const Cand c = pq.top();
            pq.pop();
            Node& left  = nodes[c.left_idx];
            Node& right = nodes[c.right_idx];
            if (!left.alive || !right.alive || left.next != c.right_idx ||
                left.start != c.left_start || right.end != c.merged_end) {
                continue;
            }
            left.end    = right.end;
            left.next   = right.next;
            right.alive = false;
            if (right.next != kNil) {
                nodes[right.next].prev = c.left_idx;
            }
            push_pair(left.prev, c.left_idx);
            push_pair(c.left_idx, left.next);
        }
        for (size_t cur = 0; cur != kNil; cur = nodes[cur].next) {
            const Node&   nd = nodes[cur];
            const int32_t r  = rank_of(piece.substr(nd.start, nd.end - nd.start));
            out->push_back(r == INT32_MAX ? (unk_id_ >= 0 ? unk_id_ : 0) : r + off);
        }
    }

    void encode_ordinary(std::string_view text, std::vector<int32_t>* out) const {
        size_t i = 0;
        while (i < text.size()) {
            const size_t e = next_pretoken_end(text, i);
            bpe_piece(text.substr(i, e - i), out);
            i = e;
        }
    }

    std::unordered_map<std::string, int32_t, TransparentStringHash, std::equal_to<>> ranks_;
    std::vector<std::string>                                                         id_to_bytes_;
    std::vector<std::string>                                                         specials_;
    std::unordered_map<std::string, int32_t, TransparentStringHash, std::equal_to<>> special_by_text_;
    std::array<std::vector<int32_t>, 256>                                            specials_by_first_byte_;
    uint32_t                                                                         num_special_ = 0;
    uint32_t                                                                         vocab_size_  = 0;
    int32_t                                                                          unk_id_      = 0;
    std::string                                                                      version_;
    SpecialTokenIds                                                                  special_ids_;
    std::vector<int32_t>                                                             grammar_terminators_;
};

} // namespace

std::vector<std::string_view> tekken_pretokenize(std::string_view text) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < text.size()) {
        const size_t e = next_pretoken_end(text, i);
        out.push_back(text.substr(i, e - i));
        i = e;
    }
    return out;
}

Status load_nemochonk_tokenizer_from_json(std::string_view tekken_json, std::unique_ptr<Tokenizer>* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "tekken tokenizer: null out");
    simdjson::dom::parser  parser;
    simdjson::dom::element root;
    const std::string      padded(tekken_json);
    if (auto e = parser.parse(padded).get(root)) return tk_err(simdjson::error_message(e));

    constexpr uint64_t kMaxSafeVocabSize = 1u << 22;

    TekkenParts           parts;
    simdjson::dom::object cfg;
    if (root["config"].get(cfg) != simdjson::SUCCESS) return tk_err("missing `config` object");
    {
        std::string_view       sv;
        double                 d = 0.0;
        simdjson::dom::element e;
        if (cfg["pattern"].get(sv) != simdjson::SUCCESS) return tk_err("missing config.pattern");
        parts.pattern = std::string(sv);
        if (cfg["version"].get(sv) == simdjson::SUCCESS) parts.version = std::string(sv);
        if (cfg["default_num_special_tokens"].get(e) != simdjson::SUCCESS || !num_of(e, &d) ||
            d < 1 || d > static_cast<double>(kMaxSafeVocabSize) || d != std::floor(d)) {
            return tk_err("missing/invalid config.default_num_special_tokens");
        }
        parts.num_special_tokens = static_cast<uint32_t>(d);
        if (cfg["default_vocab_size"].get(e) == simdjson::SUCCESS) {
            if (!num_of(e, &d) || d < 1 || d > static_cast<double>(kMaxSafeVocabSize) || d != std::floor(d)) {
                return tk_err("invalid config.default_vocab_size");
            }
            parts.vocab_size = static_cast<uint32_t>(d);
        }
    }

    {
        simdjson::dom::array vocab;
        if (root["vocab"].get(vocab) != simdjson::SUCCESS) return tk_err("missing `vocab` array");
        std::vector<std::string> by_rank;
        std::vector<uint8_t>     have;
        by_rank.reserve(vocab.size());
        for (simdjson::dom::element v : vocab) {
            double                 d = 0.0;
            simdjson::dom::element re;
            std::string_view       b64;
            if (v["rank"].get(re) != simdjson::SUCCESS || !num_of(re, &d) || d < 0 || d >= kMaxSafeVocabSize ||
                d != std::floor(d)) {
                return tk_err("vocab entry without a valid rank");
            }
            if (v["token_bytes"].get(b64) != simdjson::SUCCESS) return tk_err("vocab entry without token_bytes");
            const size_t r = static_cast<size_t>(d);
            if (r >= by_rank.size()) {
                by_rank.resize(r + 1);
                have.resize(r + 1, 0);
            }
            if (have[r]) return tk_err("duplicate vocab rank " + std::to_string(r));
            if (!b64_decode(b64, &by_rank[r])) return tk_err("bad base64 at vocab rank " + std::to_string(r));
            have[r] = 1;
        }
        const size_t keep = parts.vocab_size != 0 && parts.vocab_size > parts.num_special_tokens
                                ? std::min<size_t>(by_rank.size(), parts.vocab_size - parts.num_special_tokens)
                                : by_rank.size();
        for (size_t r = 0; r < keep; ++r) {
            if (!have[r]) return tk_err("vocab rank gap at " + std::to_string(r));
        }
        by_rank.resize(keep);
        parts.bpe_tokens = std::move(by_rank);
    }

    {
        simdjson::dom::array sp;
        if (root["special_tokens"].get(sp) != simdjson::SUCCESS) return tk_err("missing `special_tokens` array");
        for (simdjson::dom::element v : sp) {
            double                 d = 0.0;
            simdjson::dom::element re;
            std::string_view       s;
            if (v["rank"].get(re) != simdjson::SUCCESS || !num_of(re, &d) || d < 0 ||
                d >= static_cast<double>(parts.num_special_tokens) || d != std::floor(d)) {
                return tk_err("special token without a valid rank");
            }
            if (v["token_str"].get(s) != simdjson::SUCCESS) return tk_err("special token without token_str");
            const size_t id = static_cast<size_t>(d);
            if (id >= parts.special_tokens.size()) parts.special_tokens.resize(id + 1);
            if (!parts.special_tokens[id].empty()) return tk_err("duplicate special token rank " + std::to_string(id));
            parts.special_tokens[id] = std::string(s);
        }
    }

    return TekkenTokenizer::from_parts(std::move(parts), out);
}

Status load_nemochonk_tokenizer(const std::string& path, std::unique_ptr<Tokenizer>* out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (fs::is_directory(p, ec)) p /= "tekken.json";
    std::ifstream f(p, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "tekken tokenizer: cannot read " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return load_nemochonk_tokenizer_from_json(ss.str(), out);
}

} // namespace armature
