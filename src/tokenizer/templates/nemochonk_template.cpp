// src/tokenizer/templates/nemochonk_template.cpp — Mistral instruct (tekken v7+/v13/v15) chat renderer for NemoChonk.
//
// Layout:
//   <s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][{"type": "function", "function": {...}}][/AVAILABLE_TOOLS]   (before the LAST user turn)
//   [INST]user[/INST][THINK]reasoning[/THINK]assistant[TOOL_CALLS]name[ARGS]{args}</s>
//   [TOOL_RESULTS]tool output[/TOOL_RESULTS]
//
// Every text field is BPE-encoded separately with `allow_special == false` (user text can never forge control tokens).
// A trailing assistant message with `add_generation_prompt == false` is rendered as an open prefix (no </s>).

#include "../nemochonk_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace armature {
namespace {

namespace nk = nemochonk_tok;

// Re-spaces COMPACT JSON (`,` -> `, `, `:` -> `: ` outside string literals), matching Python json.dumps default.
std::string respace_compact(std::string_view compact) {
    std::string out;
    out.reserve(compact.size() + compact.size() / 4);
    bool in_str = false, esc = false;
    for (char c : compact) {
        out += c;
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == ',' || c == ':') out += ' ';
    }
    return out;
}

Status spaced_json(std::string_view raw_json, std::string* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: null out");
    std::string compact;
    if (Status s = detail::canonicalize_json(raw_json, /*sort_keys_recursive=*/false, &compact); !s.ok()) {
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: invalid JSON: " + s.message);
    }
    *out = respace_compact(compact);
    return Status::Ok();
}

class NemoChonkChatTemplate final : public ChatTemplateRenderer {
public:
    NemoChonkChatTemplate(const Tokenizer& tokenizer, nk::ControlIds ids)
        : tok_(tokenizer), ids_(ids) {}

    Status render(const std::vector<ChatMessage>& messages,
                  const ChatRenderOptions& opts,
                  std::string* out_rendered) const override {
        if (!out_rendered) return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: null out_rendered");
        std::vector<Seg> segs;
        if (Status st = build(messages, opts, &segs); !st.ok()) return st;
        out_rendered->clear();
        for (const Seg& sg : segs) {
            out_rendered->append(sg.special >= 0 ? tok_.token_piece(sg.special) : sg.text);
        }
        return Status::Ok();
    }

    Status encode_chat(const std::vector<ChatMessage>& messages,
                       const ChatRenderOptions& opts,
                       std::vector<int32_t>* out_ids,
                       bool* out_starts_in_reasoning) const override {
        if (!out_ids) return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: null out_ids");
        std::vector<Seg> segs;
        if (Status st = build(messages, opts, &segs); !st.ok()) return st;
        out_ids->clear();
        std::vector<int32_t> tmp;
        for (const Seg& sg : segs) {
            if (sg.special >= 0) {
                out_ids->push_back(sg.special);
                continue;
            }
            if (Status st = tok_.encode(sg.text, /*allow_special=*/false, &tmp); !st.ok()) return st;
            out_ids->insert(out_ids->end(), tmp.begin(), tmp.end());
        }
        if (out_starts_in_reasoning) *out_starts_in_reasoning = false;
        return Status::Ok();
    }

private:
    struct Seg {
        int32_t     special = -1;
        std::string text;
    };

    Status build(const std::vector<ChatMessage>& msgs,
                 const ChatRenderOptions& opts,
                 std::vector<Seg>* segs) const {
        auto bad = [](const std::string& m) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk chat: " + m);
        };
        auto need = [&](int32_t tid, const char* name) -> Status {
            if (tid < 0) {
                return Status::Err(ErrorCode::Unsupported, std::string("nemochonk chat: vocab has no ") + name);
            }
            return Status::Ok();
        };
        auto text    = [&](std::string_view t) { if (!t.empty()) segs->push_back(Seg{-1, std::string(t)}); };
        auto special = [&](int32_t tid) { segs->push_back(Seg{tid, std::string()}); };

        size_t last_user = msgs.size();
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (msgs[i].role == "user") last_user = i;
        }

        special(ids_.bos);
        for (size_t i = 0; i < msgs.size(); ++i) {
            const ChatMessage& m = msgs[i];
            if (m.role == "system" || m.role == "developer") {
                if (Status s = need(ids_.system_prompt, "[SYSTEM_PROMPT]"); !s.ok()) return s;
                if (Status s = need(ids_.system_prompt_end, "[/SYSTEM_PROMPT]"); !s.ok()) return s;
                special(ids_.system_prompt);
                text(m.content);
                special(ids_.system_prompt_end);
            } else if (m.role == "user") {
                if (!opts.tools.empty() && i == last_user) {
                    if (Status s = need(ids_.available_tools, "[AVAILABLE_TOOLS]"); !s.ok()) return s;
                    if (Status s = need(ids_.available_tools_end, "[/AVAILABLE_TOOLS]"); !s.ok()) return s;
                    std::string decl = "[";
                    for (size_t k = 0; k < opts.tools.size(); ++k) {
                        const ToolDeclaration& t = opts.tools[k];
                        std::string params = "{}";
                        if (!t.parameters_json.empty()) {
                            if (Status s = spaced_json(t.parameters_json, &params); !s.ok()) return s;
                        }
                        if (k) decl += ", ";
                        decl += "{\"type\": ";
                        detail::append_json_string(
                            t.type.empty() ? std::string_view("function") : std::string_view(t.type), &decl);
                        decl += ", \"function\": {\"name\": ";
                        detail::append_json_string(t.name, &decl);
                        decl += ", \"description\": ";
                        detail::append_json_string(t.description, &decl);
                        decl += ", \"parameters\": " + params + "}}";
                    }
                    decl += "]";
                    special(ids_.available_tools);
                    text(decl);
                    special(ids_.available_tools_end);
                }
                special(ids_.inst);
                text(m.content);
                special(ids_.inst_end);
            } else if (m.role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    if (Status s = need(ids_.think, "[THINK]"); !s.ok()) return s;
                    if (Status s = need(ids_.think_end, "[/THINK]"); !s.ok()) return s;
                    special(ids_.think);
                    text(m.reasoning_content);
                    special(ids_.think_end);
                }
                text(m.content);
                if (!m.tool_calls.empty()) {
                    if (Status s = need(ids_.tool_calls, "[TOOL_CALLS]"); !s.ok()) return s;
                    if (ids_.args >= 0) {
                        // v11+: one `[TOOL_CALLS]name[ARGS]{args}` group per call.
                        for (const ToolCallSpec& tc : m.tool_calls) {
                            std::string args;
                            if (Status s = spaced_json(tc.arguments_json.empty() ? "{}" : tc.arguments_json, &args);
                                !s.ok()) {
                                return bad("tool_call arguments: " + s.message);
                            }
                            special(ids_.tool_calls);
                            text(tc.name);
                            special(ids_.args);
                            text(args);
                        }
                    } else {
                        // Legacy (no [ARGS] token): `[TOOL_CALLS][{"name": .., "arguments": {..}}, ...]`.
                        std::string arr = "[";
                        for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                            const ToolCallSpec& tc = m.tool_calls[k];
                            std::string args;
                            if (Status s = spaced_json(tc.arguments_json.empty() ? "{}" : tc.arguments_json, &args);
                                !s.ok()) {
                                return bad("tool_call arguments: " + s.message);
                            }
                            if (k) arr += ", ";
                            arr += "{\"name\": ";
                            detail::append_json_string(tc.name, &arr);
                            arr += ", \"arguments\": " + args + "}";
                        }
                        arr += "]";
                        special(ids_.tool_calls);
                        text(arr);
                    }
                }
                const bool open_prefix = (i + 1 == msgs.size()) && !opts.add_generation_prompt;
                if (!open_prefix) special(ids_.eos);
            } else if (m.role == "tool") {
                if (Status s = need(ids_.tool_results, "[TOOL_RESULTS]"); !s.ok()) return s;
                if (Status s = need(ids_.tool_results_end, "[/TOOL_RESULTS]"); !s.ok()) return s;
                special(ids_.tool_results);
                text(m.content);
                special(ids_.tool_results_end);
            } else {
                return bad("unsupported role '" + m.role + "'");
            }
        }
        return Status::Ok();
    }

    const Tokenizer& tok_;
    nk::ControlIds   ids_;
};

} // namespace

Status create_nemochonk_chat_template(const Tokenizer& tokenizer, std::unique_ptr<ChatTemplateRenderer>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "create_nemochonk_chat_template out pointer is null");
    }
    const nk::ControlIds ids = nk::resolve_control_ids(tokenizer);
    if (ids.bos < 0 || ids.eos < 0 || ids.inst < 0 || ids.inst_end < 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "NemoChonk tokenizer is missing mandatory control tokens (<s>, </s>, [INST], [/INST])");
    }
    *out = std::make_unique<NemoChonkChatTemplate>(tokenizer, ids);
    return Status::Ok();
}

} // namespace armature
