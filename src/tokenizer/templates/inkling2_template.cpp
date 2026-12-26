// src/tokenizer/templates/inkling2_template.cpp — Exact Inkling-2-Mini `chat_template.jinja` renderer
// (v0.18.0 `chat_template.cpp`, moved verbatim behind the v2 `ChatTemplateRenderer` interface).
//
// 100% character-for-character and token-for-token parity with HF `chat_template.jinja`:
//   - Reasoning effort map: none=0, minimal=0.1, low=0.2, medium=0.7, high=0.9, xhigh=0.99, max=0.99
//   - Default effort 0.9; exact Python float formatting (0.0 -> "0", 0.125 -> "0.125", 1e-5 -> "1e-05")
//   - `enable_thinking = false` takes top precedence: sets effort to "0" (even if an explicit effort is also
//     passed) and, when `add_generation_prompt` is true, `tools` is empty, and the last message is not an
//     assistant message, prefills `<|message_model|><|content_text|>` so Inkling-2-Mini cannot open a
//     `<|content_thinking|>` block (`contract_check` 8/8 parity; mirrors `muse_glimmer_template.cpp`).
//   - When `enable_thinking` is unset, explicit effort `"none"` / `0.0` also disables thinking (and prefills
//     `<|message_model|><|content_text|>` when no tools are present); `enable_thinking = true` never prefills.
//   - Tool declarations with recursively sorted compact JSON (separators=(",",":"), ensure_ascii=false)
//   - Tool invocations with {"name":...,"args":{...}}, top-level args sorted (dictsort case_sensitive=true)
//   - Default (thinking enabled): NO generation prompt (model emits <|message_model|> itself).
//   - Segment-level, injection-safe `encode_chat`: framing specials emitted as ids, every data segment
//     encoded independently with `allow_special = false` (no cross-segment merges)

#include "../inkling2_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace armature {
namespace {

constexpr double kDefaultEffort = 0.9;
constexpr double kMaxEffort     = 0.99;

std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r' ||
                           sv.front() == '\v' || sv.front() == '\f')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r' ||
                           sv.back() == '\v' || sv.back() == '\f')) {
        sv.remove_suffix(1);
    }
    return sv;
}

bool lookup_effort_name(std::string_view key, double* out) noexcept {
    if (key == "none")    { *out = 0.0;  return true; }
    if (key == "minimal") { *out = 0.1;  return true; }
    if (key == "low")     { *out = 0.2;  return true; }
    if (key == "medium")  { *out = 0.7;  return true; }
    if (key == "high")    { *out = 0.9;  return true; }
    if (key == "xhigh")   { *out = 0.99; return true; }
    if (key == "max")     { *out = 0.99; return true; }
    return false;
}

struct ThinkingResolution {
    double effort   = kDefaultEffort;
    bool   disabled = false;
};

// Resolve effort and thinking-disabled state (matches muse_glimmer_template.cpp precedence):
//   1. `enable_thinking == false` always wins -> effort = 0.0, disabled = true.
//   2. `enable_thinking == true` keeps disabled = false even if effort is "none" / 0.0.
//   3. `enable_thinking` unset -> effort == 0.0 ("none" or numeric 0.0) sets disabled = true.
Status resolve_thinking(const ChatRenderOptions& opts, ThinkingResolution* out) {
    if (opts.enable_thinking.has_value() && !*opts.enable_thinking) {
        out->effort   = 0.0;
        out->disabled = true;
        return Status::Ok();
    }
    double num = kDefaultEffort;
    if (opts.reasoning_effort_str.has_value()) {
        std::string_view key = trim_ascii(*opts.reasoning_effort_str);
        if (!lookup_effort_name(key, &num)) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "Unknown reasoning_effort: " + *opts.reasoning_effort_str);
        }
    } else if (opts.reasoning_effort_num.has_value()) {
        num = *opts.reasoning_effort_num;
    }
    if (std::isnan(num) || num < 0.0 || num > kMaxEffort) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "reasoning_effort must be in [0.0, 0.99]");
    }
    const bool force_enabled = opts.enable_thinking.has_value() && *opts.enable_thinking;
    out->effort   = num;
    out->disabled = !force_enabled && (num == 0.0);
    return Status::Ok();
}

bool should_prefill_content(const std::vector<ChatMessage>& messages,
                            const ChatRenderOptions& opts,
                            bool thinking_disabled) noexcept {
    return thinking_disabled && opts.add_generation_prompt && opts.tools.empty() &&
           (messages.empty() || messages.back().role != "assistant");
}

std::string format_effort_string(double num) {
    if (num == 0.0) {
        return "0";
    }
    return detail::format_python_float(num);
}

Status build_tools_json(const std::vector<ToolDeclaration>& tools, std::string* out_json) {
    out_json->clear();
    out_json->push_back('[');
    for (size_t i = 0; i < tools.size(); ++i) {
        if (i > 0) out_json->push_back(',');
        const auto& t = tools[i];
        std::string params_canon = "{}";
        if (!t.parameters_json.empty()) {
            Status st = detail::canonicalize_json(t.parameters_json, /*sort_keys_recursive=*/true, &params_canon);
            if (!st.ok()) return st;
        }
        // Alphabetical keys: description, name, parameters, type (matches sort_keys=true).
        out_json->append("{\"description\":");
        detail::append_json_string(t.description, out_json);
        out_json->append(",\"name\":");
        detail::append_json_string(t.name, out_json);
        out_json->append(",\"parameters\":");
        out_json->append(params_canon);
        out_json->append(",\"type\":");
        detail::append_json_string(t.type.empty() ? std::string_view("function") : std::string_view(t.type),
                                   out_json);
        out_json->push_back('}');
    }
    out_json->push_back(']');
    return Status::Ok();
}

std::string resolve_tool_author(const ChatMessage& msg, const std::vector<ChatMessage>& all_msgs) {
    if (!msg.name.empty()) {
        return msg.name;
    }
    if (msg.tool_call_id.empty()) {
        return {};
    }
    std::string author;
    for (const auto& prev : all_msgs) {
        if (prev.role == "assistant" && !prev.tool_calls.empty()) {
            for (const auto& tc : prev.tool_calls) {
                if (tc.id == msg.tool_call_id && !tc.name.empty()) {
                    author.append(tc.name);
                }
            }
        }
    }
    return author;
}

class Inkling2ChatTemplate final : public ChatTemplateRenderer {
public:
    Inkling2ChatTemplate(const Tokenizer& tokenizer, const inkling2_tok::ControlIds& ids)
        : tokenizer_(tokenizer), ids_(ids) {}

    Status render(const std::vector<ChatMessage>& messages,
                  const ChatRenderOptions& opts,
                  std::string* out_rendered) const override;

    Status encode_chat(const std::vector<ChatMessage>& messages,
                       const ChatRenderOptions& opts,
                       std::vector<int32_t>* out_ids,
                       bool* out_starts_in_reasoning) const override;

private:
    bool role_to_token(std::string_view role, std::string_view* out_str, int32_t* out_id) const noexcept {
        if (role == "user")      { *out_str = inkling2_tok::kLitMsgUser;   *out_id = ids_.msg_user;   return true; }
        if (role == "assistant") { *out_str = inkling2_tok::kLitMsgModel;  *out_id = ids_.msg_model;  return true; }
        if (role == "system")    { *out_str = inkling2_tok::kLitMsgSystem; *out_id = ids_.msg_system; return true; }
        if (role == "tool")      { *out_str = inkling2_tok::kLitMsgTool;   *out_id = ids_.msg_tool;   return true; }
        return false;
    }

    const Tokenizer&         tokenizer_;
    inkling2_tok::ControlIds ids_;
};

Status Inkling2ChatTemplate::render(const std::vector<ChatMessage>& messages,
                                    const ChatRenderOptions& opts,
                                    std::string* out_rendered) const {
    if (!out_rendered) {
        return Status::Err(ErrorCode::InvalidArgument, "out_rendered is null");
    }
    ThinkingResolution thinking;
    Status st = resolve_thinking(opts, &thinking);
    if (!st.ok()) return st;

    const std::string effort_block =
        "<|message_system|><|content_text|>Thinking effort level: " +
        format_effort_string(thinking.effort) + "<|end_message|>";

    std::string out;
    out.reserve(512);

    // 1. Optional tool declarations block (always first).
    if (!opts.tools.empty()) {
        std::string tools_json;
        st = build_tools_json(opts.tools, &tools_json);
        if (!st.ok()) return st;
        out.append("<|message_system|>tool_declare<|content_xml|>");
        out.append(tools_json);
        out.append("<|end_message|>");
    }

    // 2. Messages loop.
    bool effort_emitted = false;
    for (const auto& msg : messages) {
        std::string_view role_str;
        int32_t role_id = -1;
        if (!role_to_token(msg.role, &role_str, &role_id)) {
            return Status::Err(ErrorCode::InvalidArgument, "Unknown message role: " + msg.role);
        }
        if (!effort_emitted && msg.role != "system") {
            out.append(effort_block);
            effort_emitted = true;
        }

        std::string rtok(role_str);
        if (msg.role == "tool") {
            rtok.append(resolve_tool_author(msg, messages));
        } else if (msg.role == "assistant" && !msg.name.empty()) {
            rtok.append(msg.name);
        }

        // Assistant reasoning block.
        if (msg.role == "assistant" && !msg.reasoning_content.empty()) {
            out.append(rtok);
            out.append("<|content_thinking|>");
            out.append(msg.reasoning_content);
            out.append("<|end_message|>");
        }

        // Content text block (matches chat_template.jinja line 75 exactly).
        const bool suppress_empty_assistant =
            (msg.role == "assistant" && (!msg.tool_calls.empty() || !msg.reasoning_content.empty()));
        if (!msg.content.empty() || !suppress_empty_assistant) {
            out.append(rtok);
            out.append("<|content_text|>");
            out.append(msg.content);
            out.append("<|end_message|>");
        }

        // Assistant tool call blocks.
        if (msg.role == "assistant" && !msg.tool_calls.empty()) {
            for (const auto& tc : msg.tool_calls) {
                if (!msg.name.empty() && msg.name != tc.name) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "assistant name " + msg.name +
                                           " does not match its tool call " + tc.name);
                }
                std::string args_canon;
                st = detail::canonicalize_tool_args_json(tc.arguments_json, &args_canon);
                if (!st.ok()) return st;

                out.append("<|message_model|>");
                out.append(tc.name);
                out.append("<|content_invoke_tool_json|>{\"name\":");
                detail::append_json_string(tc.name, &out);
                out.append(",\"args\":");
                out.append(args_canon);
                out.append("}<|end_message|>");
            }
        }

        // Assistant turn close sentinel.
        if (msg.role == "assistant") {
            out.append("<|content_model_end_sampling|>");
        }
    }

    if (!effort_emitted) {
        out.append(effort_block);
    }

    if (should_prefill_content(messages, opts, thinking.disabled)) {
        out.append(inkling2_tok::kLitMsgModel);
        out.append(inkling2_tok::kLitContentText);
    }

    *out_rendered = std::move(out);
    return Status::Ok();
}

Status Inkling2ChatTemplate::encode_chat(const std::vector<ChatMessage>& messages,
                                         const ChatRenderOptions& opts,
                                         std::vector<int32_t>* out_ids,
                                         bool* out_starts_in_reasoning) const {
    if (!out_ids) {
        return Status::Err(ErrorCode::InvalidArgument, "out_ids is null");
    }
    if (out_starts_in_reasoning) {
        *out_starts_in_reasoning = false;  // Inkling never starts inside reasoning
    }
    ThinkingResolution thinking;
    Status st = resolve_thinking(opts, &thinking);
    if (!st.ok()) return st;

    out_ids->clear();
    size_t est_chars = 64u;
    for (const auto& msg : messages) {
        est_chars += msg.content.size() + msg.reasoning_content.size() + 16u;
    }
    out_ids->reserve(est_chars / 3u + 32u);
    std::vector<int32_t> tmp;
    tmp.reserve(est_chars / 3u + 16u);

    auto append_text = [&](std::string_view text) -> Status {
        if (text.empty()) return Status::Ok();
        Status enc_st = tokenizer_.encode(text, /*allow_special=*/false, &tmp);
        if (!enc_st.ok()) return enc_st;
        out_ids->insert(out_ids->end(), tmp.begin(), tmp.end());
        return Status::Ok();
    };

    auto append_block = [&](int32_t role_id,
                            std::string_view author,
                            int32_t kind_id,
                            std::string_view body) -> Status {
        out_ids->push_back(role_id);
        if (!author.empty()) {
            Status s = append_text(author);
            if (!s.ok()) return s;
        }
        out_ids->push_back(kind_id);
        if (!body.empty()) {
            Status s = append_text(body);
            if (!s.ok()) return s;
        }
        out_ids->push_back(ids_.end_message);
        return Status::Ok();
    };

    const std::string effort_body = "Thinking effort level: " + format_effort_string(thinking.effort);

    // 1. Optional tool declarations block.
    if (!opts.tools.empty()) {
        std::string tools_json;
        st = build_tools_json(opts.tools, &tools_json);
        if (!st.ok()) return st;
        st = append_block(ids_.msg_system, "tool_declare", ids_.content_xml, tools_json);
        if (!st.ok()) return st;
    }

    // 2. Messages loop.
    bool effort_emitted = false;
    for (const auto& msg : messages) {
        std::string_view role_str;
        int32_t role_id = -1;
        if (!role_to_token(msg.role, &role_str, &role_id)) {
            return Status::Err(ErrorCode::InvalidArgument, "Unknown message role: " + msg.role);
        }
        if (!effort_emitted && msg.role != "system") {
            st = append_block(ids_.msg_system, {}, ids_.content_text, effort_body);
            if (!st.ok()) return st;
            effort_emitted = true;
        }

        std::string author;
        if (msg.role == "tool") {
            author = resolve_tool_author(msg, messages);
        } else if (msg.role == "assistant" && !msg.name.empty()) {
            author = msg.name;
        }

        if (msg.role == "assistant" && !msg.reasoning_content.empty()) {
            st = append_block(role_id, author, ids_.content_thinking, msg.reasoning_content);
            if (!st.ok()) return st;
        }

        const bool suppress_empty_assistant =
            (msg.role == "assistant" && (!msg.tool_calls.empty() || !msg.reasoning_content.empty()));
        if (!msg.content.empty() || !suppress_empty_assistant) {
            st = append_block(role_id, author, ids_.content_text, msg.content);
            if (!st.ok()) return st;
        }

        if (msg.role == "assistant" && !msg.tool_calls.empty()) {
            for (const auto& tc : msg.tool_calls) {
                if (!msg.name.empty() && msg.name != tc.name) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "assistant name " + msg.name +
                                           " does not match its tool call " + tc.name);
                }
                std::string args_canon;
                st = detail::canonicalize_tool_args_json(tc.arguments_json, &args_canon);
                if (!st.ok()) return st;

                std::string payload;
                payload.append("{\"name\":");
                detail::append_json_string(tc.name, &payload);
                payload.append(",\"args\":");
                payload.append(args_canon);
                payload.push_back('}');

                st = append_block(ids_.msg_model, tc.name, ids_.invoke_tool_json, payload);
                if (!st.ok()) return st;
            }
        }

        if (msg.role == "assistant") {
            out_ids->push_back(ids_.eos);
        }
    }

    if (!effort_emitted) {
        st = append_block(ids_.msg_system, {}, ids_.content_text, effort_body);
        if (!st.ok()) return st;
    }

    if (should_prefill_content(messages, opts, thinking.disabled)) {
        out_ids->push_back(ids_.msg_model);
        out_ids->push_back(ids_.content_text);
    }

    return Status::Ok();
}

} // namespace

Status create_inkling2_chat_template(const Tokenizer& tokenizer, std::unique_ptr<ChatTemplateRenderer>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "create_inkling2_chat_template out pointer is null");
    }
    inkling2_tok::ControlIds ids;
    Status st = inkling2_tok::resolve_control_ids(tokenizer, &ids, /*require_all=*/true);
    if (!st.ok()) return st;
    *out = std::make_unique<Inkling2ChatTemplate>(tokenizer, ids);
    return Status::Ok();
}

} // namespace armature
