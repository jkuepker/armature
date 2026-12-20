// src/tokenizer/parsers/parser_factory.cpp — Open string-keyed StreamDeltaParser factory.
// Checks externally registered parsers first, then built-in model families, falling back to
// a UTF-8-safe pass-through content parser.

#include "../tokenizer_internal.hpp"
#include "armature/registry.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace armature {
namespace {

std::mutex& parser_reg_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<std::string, ParserFactoryFn>& parser_registry() {
    static std::unordered_map<std::string, ParserFactoryFn> reg;
    return reg;
}

class PassthroughContentParser final : public StreamDeltaParser {
public:
    explicit PassthroughContentParser(const Tokenizer& tokenizer)
        : tokenizer_(tokenizer), fast_view_(dynamic_cast<const detail::VocabFastView*>(&tokenizer)) {}

    void reset() override { utf8_buf_.clear(); }

    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas || is_special(token_id)) return;
        utf8_buf_.append(tokenizer_.token_piece(token_id));
        emit(detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false), out_deltas);
    }

    void flush(std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;
        emit(detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true), out_deltas);
    }

private:
    bool is_special(int32_t token_id) const {
        const SpecialTokenIds& sp = tokenizer_.special_ids();
        if (token_id == sp.eos || token_id == sp.pad || token_id == sp.bos ||
            std::find(sp.stop_ids.begin(), sp.stop_ids.end(), token_id) != sp.stop_ids.end()) {
            return true;
        }
        if (fast_view_) return fast_view_->is_special_token(token_id);
        const std::string piece = tokenizer_.token_piece(token_id);
        if (piece.empty()) return false;
        std::optional<int32_t> sid = tokenizer_.special_token_id(piece);
        return sid.has_value() && *sid == token_id;
    }

    static void emit(std::string text, std::vector<ParsedStreamDelta>* out_deltas) {
        if (text.empty()) return;
        ParsedStreamDelta d;
        d.channel = DeltaChannel::Content;
        d.text = std::move(text);
        out_deltas->push_back(std::move(d));
    }

    const Tokenizer&             tokenizer_;
    const detail::VocabFastView* fast_view_ = nullptr;
    std::string                  utf8_buf_;
};

} // namespace

void register_stream_parser(std::string tokenizer_kind, ParserFactoryFn factory) {
    if (tokenizer_kind.empty() || !factory) return;
    std::lock_guard<std::mutex> lk(parser_reg_mu());
    parser_registry()[std::move(tokenizer_kind)] = std::move(factory);
}

std::unique_ptr<StreamDeltaParser> StreamDeltaParser::create(const Tokenizer& tokenizer,
                                                             bool starts_in_reasoning) {
    const std::string kind = tokenizer.kind();
    ParserFactoryFn custom;
    {
        std::lock_guard<std::mutex> lk(parser_reg_mu());
        auto it = parser_registry().find(kind);
        if (it != parser_registry().end()) custom = it->second;
    }
    if (custom) {
        return custom(tokenizer, starts_in_reasoning);
    }
    if (kind == tokenizers::kTiktokenO200k) {
        return create_inkling2_reasoning_parser(tokenizer, starts_in_reasoning);
    }
    if (kind == tokenizers::kTiktokenQwen4 || kind == tokenizers::kHfBpeQwen4) {
        return create_qwen4_reasoning_parser(tokenizer, starts_in_reasoning);
    }
    if (kind == tokenizers::kHfBpeDeepSeekV41) {
        return create_deepseek_v41_reasoning_parser(tokenizer, starts_in_reasoning);
    }
    if (kind == tokenizers::kHfBpeMuseGlimmer) {
        return create_muse_glimmer_reasoning_parser(tokenizer, starts_in_reasoning);
    }
    if (kind == tokenizers::kHfBpeNemoChonk) {
        return create_nemochonk_reasoning_parser(tokenizer, starts_in_reasoning);
    }
    return std::make_unique<PassthroughContentParser>(tokenizer);
}

} // namespace armature
