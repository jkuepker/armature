// src/tokenizer/parsers/nemochonk_parser.cpp — Streaming [THINK] / [TOOL_CALLS] parser for NemoChonk (tekken v15).
//
// Generated-token state machine:
//   - Content by default (or Reasoning when `starts_in_reasoning == true`);
//   - [THINK] .. [/THINK] -> DeltaChannel::Reasoning;
//   - [TOOL_CALLS] name [[CALL_ID] id] [ARGS] {json} -> one DeltaChannel::ToolCall delta per call, finalized at the
//     next [TOOL_CALLS], at </s>, or on flush. Unparseable calls are surfaced verbatim on DeltaChannel::Content.

#include "../nemochonk_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace armature {
namespace {

namespace nk = nemochonk_tok;

std::string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

class NemoChonkStreamParser final : public StreamDeltaParser {
public:
    NemoChonkStreamParser(const Tokenizer& tok, bool starts_in_reasoning)
        : tok_(tok),
          fast_view_(dynamic_cast<const detail::VocabFastView*>(&tok)),
          ids_(nk::resolve_control_ids(tok)),
          start_in_reasoning_(starts_in_reasoning),
          state_(starts_in_reasoning ? State::Reasoning : State::Content) {}

    void reset() override {
        state_ = start_in_reasoning_ ? State::Reasoning : State::Content;
        pending_.clear();
        tool_name_.clear();
        tool_id_.clear();
        tool_args_.clear();
        saw_args_        = false;
        saw_call_id_     = false;
        next_tool_index_ = 0;
    }

    void feed(int32_t tid, std::vector<ParsedStreamDelta>* out) override {
        if (!out) return;
        if (ids_.tool_calls >= 0 && tid == ids_.tool_calls) {
            if (in_tool()) finish_tool_call(out);
            else emit_text(out, true);
            state_ = State::ToolName;
            return;
        }
        if (ids_.eos >= 0 && tid == ids_.eos) {
            if (in_tool()) finish_tool_call(out);
            else emit_text(out, true);
            return;
        }
        if (in_tool()) {
            if (ids_.args >= 0 && tid == ids_.args) {
                state_ = State::ToolArgs;
                saw_args_ = true;
                return;
            }
            if (ids_.call_id >= 0 && tid == ids_.call_id) {
                state_ = State::ToolCallId;
                saw_call_id_ = true;
                return;
            }
            if (is_special(tid)) return;
            const std::string piece = tok_.token_piece(tid);
            if (state_ == State::ToolName) tool_name_ += piece;
            else if (state_ == State::ToolCallId) tool_id_ += piece;
            else tool_args_ += piece;
            return;
        }
        if ((ids_.think >= 0 && tid == ids_.think) || (ids_.think_end >= 0 && tid == ids_.think_end)) {
            emit_text(out, true);
            state_ = (tid == ids_.think) ? State::Reasoning : State::Content;
            return;
        }
        if (is_special(tid)) return;
        pending_ += tok_.token_piece(tid);
        emit_text(out, false);
    }

    void flush(std::vector<ParsedStreamDelta>* out) override {
        if (!out) return;
        if (in_tool()) finish_tool_call(out);
        emit_text(out, true);
    }

private:
    enum class State : uint8_t { Content, Reasoning, ToolName, ToolCallId, ToolArgs };

    bool in_tool() const noexcept {
        return state_ == State::ToolName || state_ == State::ToolCallId || state_ == State::ToolArgs;
    }

    bool is_special(int32_t tid) const {
        if (fast_view_) return fast_view_->is_special_token(tid);
        const std::string piece = tok_.token_piece(tid);
        if (piece.empty()) return false;
        const std::optional<int32_t> sid = tok_.special_token_id(piece);
        return sid.has_value() && *sid == tid;
    }

    void emit_text(std::vector<ParsedStreamDelta>* out, bool final_flush) {
        if (pending_.empty()) return;
        std::string text = detail::drain_utf8_buffer(&pending_, final_flush);
        if (text.empty()) return;
        ParsedStreamDelta d;
        d.channel            = (state_ == State::Reasoning) ? DeltaChannel::Reasoning : DeltaChannel::Content;
        d.is_reasoning_token = (state_ == State::Reasoning);
        d.text               = std::move(text);
        out->push_back(std::move(d));
    }

    void finish_tool_call(std::vector<ParsedStreamDelta>* out) {
        const std::string name = trim(tool_name_);
        ToolCallSpec      spec;
        const bool        ok = saw_args_ && !name.empty() &&
                               detail::canonicalize_tool_args_json(trim(tool_args_), &spec.arguments_json).ok();
        if (ok) {
            spec.name = name;
            const std::string cid = trim(tool_id_);
            spec.id = cid.empty() ? "call_" + std::to_string(next_tool_index_) : cid;
            ParsedStreamDelta d;
            d.channel         = DeltaChannel::ToolCall;
            d.tool_call       = std::move(spec);
            d.tool_call_index = next_tool_index_++;
            out->push_back(std::move(d));
        } else {
            std::string raw = (ids_.tool_calls >= 0 ? tok_.token_piece(ids_.tool_calls) : std::string()) + tool_name_;
            if (saw_call_id_) {
                raw += (ids_.call_id >= 0 ? tok_.token_piece(ids_.call_id) : std::string()) + tool_id_;
            }
            if (saw_args_) {
                raw += (ids_.args >= 0 ? tok_.token_piece(ids_.args) : std::string()) + tool_args_;
            }
            ParsedStreamDelta d;
            d.channel = DeltaChannel::Content;
            d.text    = detail::sanitize_utf8(raw);
            out->push_back(std::move(d));
        }
        tool_name_.clear();
        tool_id_.clear();
        tool_args_.clear();
        saw_args_    = false;
        saw_call_id_ = false;
        state_       = State::Content;
    }

    const Tokenizer&             tok_;
    const detail::VocabFastView* fast_view_ = nullptr;
    nk::ControlIds               ids_;
    bool                         start_in_reasoning_ = false;
    State                        state_              = State::Content;
    std::string                  pending_;
    std::string                  tool_name_;
    std::string                  tool_id_;
    std::string                  tool_args_;
    bool                         saw_args_        = false;
    bool                         saw_call_id_     = false;
    uint32_t                     next_tool_index_ = 0;
};

} // namespace

std::unique_ptr<StreamDeltaParser> create_nemochonk_reasoning_parser(const Tokenizer& tokenizer,
                                                                     bool starts_in_reasoning) {
    return std::make_unique<NemoChonkStreamParser>(tokenizer, starts_in_reasoning);
}

} // namespace armature
