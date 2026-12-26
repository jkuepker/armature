// tests/unit/test_model_frontends.cpp — Unit tests for Muse-Glimmer-1.5 (enable_thinking=false fix,
// effort precedence, allow_role_prefix_ parser fix) and NemoChonk (Tekken v15 tokenizer, pretokenizer,
// chat template, streaming [THINK]/[TOOL_CALLS] parser, and JsonSchemaGrammar integration).

#include "armature/tokenizer.hpp"
#include "tokenizer/inkling2_specials.hpp"
#include "tokenizer/muse_glimmer_specials.hpp"
#include "tokenizer/nemochonk_specials.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "../test_check.hpp"

#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace armature;

namespace {

// Minimal in-memory mock tokenizer carrying Muse-Glimmer control literals so template & parser tests run
// with zero external checkpoint files.
class MockMuseGlimmerTokenizer final : public Tokenizer {
public:
    MockMuseGlimmerTokenizer() {
        int32_t next = 256;
        auto add_sp = [&](std::string_view lit) {
            const int32_t id = next++;
            sp_to_id_[std::string(lit)] = id;
            id_to_sp_[id] = std::string(lit);
            return id;
        };
        specials_.bos = add_sp(muse_glimmer_tok::kLitBos);
        specials_.eos = add_sp(muse_glimmer_tok::kLitEos);
        add_sp(muse_glimmer_tok::kLitEom);
        const int32_t eot = add_sp(muse_glimmer_tok::kLitEot);
        specials_.pad = add_sp(muse_glimmer_tok::kLitPad);
        add_sp(muse_glimmer_tok::kLitStart);
        add_sp(muse_glimmer_tok::kLitMessage);
        specials_.stop_ids = {specials_.eos, eot};
        vocab_size_ = static_cast<uint32_t>(next);
    }

    std::string            kind() const override { return std::string(tokenizers::kHfBpeMuseGlimmer); }
    uint32_t               vocab_size_real() const noexcept override { return vocab_size_; }
    const SpecialTokenIds& special_ids() const noexcept override { return specials_; }
    int32_t                eos_token_id() const noexcept override { return specials_.eos; }
    int32_t                pad_token_id() const noexcept override { return specials_.pad; }

    Status encode(std::string_view text, bool /*allow_special*/, std::vector<int32_t>* out_ids) const override {
        out_ids->clear();
        for (unsigned char c : text) out_ids->push_back(static_cast<int32_t>(c));
        return Status::Ok();
    }

    std::string decode(const int32_t* ids, size_t count, bool skip_special) const override {
        std::string out;
        for (size_t i = 0; i < count; ++i) {
            const int32_t id = ids[i];
            if (auto it = id_to_sp_.find(id); it != id_to_sp_.end()) {
                if (!skip_special) out += it->second;
            } else if (id >= 0 && id < 256) {
                out.push_back(static_cast<char>(id));
            }
        }
        return out;
    }

    std::string token_piece(int32_t token_id) const override {
        if (auto it = id_to_sp_.find(token_id); it != id_to_sp_.end()) return it->second;
        if (token_id >= 0 && token_id < 256) return std::string(1, static_cast<char>(token_id));
        return {};
    }

    std::optional<int32_t> special_token_id(std::string_view literal) const override {
        auto it = sp_to_id_.find(std::string(literal));
        if (it == sp_to_id_.end()) return std::nullopt;
        return it->second;
    }

private:
    SpecialTokenIds                           specials_;
    uint32_t                                  vocab_size_ = 256;
    std::unordered_map<std::string, int32_t>  sp_to_id_;
    std::unordered_map<int32_t, std::string>  id_to_sp_;
};

std::string b64_encode(std::string_view in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i + 3 <= in.size()) {
        const uint32_t v = (static_cast<uint32_t>(static_cast<uint8_t>(in[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(in[i + 1])) << 8) |
                           static_cast<uint32_t>(static_cast<uint8_t>(in[i + 2]));
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(kTab[(v >> 6) & 63]);
        out.push_back(kTab[v & 63]);
        i += 3;
    }
    if (i < in.size()) {
        const uint32_t b0 = static_cast<uint8_t>(in[i]);
        const uint32_t b1 = (i + 1 < in.size()) ? static_cast<uint8_t>(in[i + 1]) : 0u;
        const uint32_t v = (b0 << 16) | (b1 << 8);
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < in.size()) ? kTab[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

std::string build_synthetic_tekken_json() {
    std::string json = "{\"config\":{\"pattern\":";
    detail::append_json_string(nemochonk_tok::kTekkenPattern, &json);
    json += ",\"default_num_special_tokens\":32,\"default_vocab_size\":291,\"version\":\"v15\"},\"special_tokens\":[";
    const std::pair<int, const char*> specials[] = {
        {0, "<unk>"},
        {1, "<s>"},
        {2, "</s>"},
        {3, "[INST]"},
        {4, "[/INST]"},
        {5, "[AVAILABLE_TOOLS]"},
        {6, "[/AVAILABLE_TOOLS]"},
        {7, "[TOOL_RESULTS]"},
        {8, "[/TOOL_RESULTS]"},
        {9, "[TOOL_CALLS]"},
        {10, "[IMG]"},
        {11, "<pad>"},
        {17, "[SYSTEM_PROMPT]"},
        {18, "[/SYSTEM_PROMPT]"},
        {20, "[THINK]"},
        {21, "[/THINK]"},
        {22, "[ARGS]"},
        {23, "[CALL_ID]"},
    };
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
        if (i) json += ",";
        json += "{\"rank\":" + std::to_string(specials[i].first) + ",\"token_str\":";
        detail::append_json_string(specials[i].second, &json);
        json += ",\"is_control\":true}";
    }
    json += "],\"vocab\":[";
    // Ranks 0..255 = single bytes, 256 = "he", 257 = "ll", 258 = "hello" (demonstrating BPE merge ranks).
    std::vector<std::string> toks;
    toks.reserve(259);
    for (int b = 0; b < 256; ++b) toks.emplace_back(1, static_cast<char>(b));
    toks.emplace_back("he");
    toks.emplace_back("ll");
    toks.emplace_back("hello");
    for (size_t r = 0; r < toks.size(); ++r) {
        if (r) json += ",";
        json += "{\"rank\":" + std::to_string(r) + ",\"token_bytes\":\"" + b64_encode(toks[r]) + "\"}";
    }
    json += "]}";
    return json;
}

void test_muse_glimmer_thinking_and_parser() {
    MockMuseGlimmerTokenizer tok;
    std::unique_ptr<ChatTemplateRenderer> tpl;
    CHECK(ChatTemplateRenderer::create(families::kMuseGlimmer, tok, &tpl).ok());

    const std::vector<ChatMessage> msgs = {
        ChatMessage{"user", "What is 2+2?", "", "", "", {}},
    };

    // 1. Default: no system block, generation prompt ends at `<|start|>assistant`.
    std::string rendered;
    CHECK(tpl->render(msgs, {}, &rendered).ok());
    CHECK(rendered == "<|begin_of_text|><|start|>user<|message|>What is 2+2?<|eot|><|start|>assistant");

    // 2. enable_thinking=false without tools: emits `Reasoning strength: none.` + directive + prefills `to=user<|message|>`.
    ChatRenderOptions no_think;
    no_think.enable_thinking = false;
    no_think.reasoning_effort_str = "high"; // enable_thinking=false MUST win!
    CHECK(tpl->render(msgs, no_think, &rendered).ok());
    CHECK(rendered.find("Reasoning strength: none.") != std::string::npos);
    CHECK(rendered.find("Do not use the \"self\" reasoning channel; respond directly to the user.") != std::string::npos);
    CHECK(rendered.ends_with("<|start|>assistant to=user<|message|>"));

    // 3. enable_thinking=false WITH tools: emits directive, keeps `<|start|>assistant` so `to=<tool>` stays reachable.
    ChatRenderOptions no_think_tools = no_think;
    no_think_tools.tools.push_back(ToolDeclaration{"function", "calc", "Add", "{\"type\":\"object\"}"});
    CHECK(tpl->render(msgs, no_think_tools, &rendered).ok());
    CHECK(rendered.find("respond directly or invoke a tool.") != std::string::npos);
    CHECK(rendered.ends_with("<|start|>assistant"));
    CHECK(!rendered.ends_with("<|start|>assistant to=user<|message|>"));

    // 4. enable_thinking=true with effort="none": MUST NOT disable thinking or prefill `to=user`.
    ChatRenderOptions force_think;
    force_think.enable_thinking = true;
    force_think.reasoning_effort_str = "none";
    CHECK(tpl->render(msgs, force_think, &rendered).ok());
    CHECK(rendered.find("Reasoning strength: none<|eot|>") != std::string::npos);
    CHECK(rendered.ends_with("<|start|>assistant"));

    // 5. enable_thinking unset + numeric 0: disables thinking and prefills `to=user<|message|>`.
    ChatRenderOptions zero_num;
    zero_num.reasoning_effort_num = 0.0;
    CHECK(tpl->render(msgs, zero_num, &rendered).ok());
    CHECK(rendered.find("Reasoning strength: 0.") != std::string::npos);
    CHECK(rendered.ends_with("<|start|>assistant to=user<|message|>"));

    // 6. Parser `allow_role_prefix_` fix: after `to=user<|message|>` prefill, bare content starting with
    //    "assistant" MUST NOT be swallowed as a header!
    auto parser = StreamDeltaParser::create(tok, /*starts_in_reasoning=*/false);
    auto* bf = dynamic_cast<detail::ByteFeedable*>(parser.get());
    CHECK(bf != nullptr);
    std::vector<ParsedStreamDelta> deltas;
    bf->feed_bytes("assistant says hi<|eot|>", &deltas);
    parser->flush(&deltas);
    std::string content;
    for (const auto& d : deltas) {
        CHECK(d.channel == DeltaChannel::Content);
        content += d.text;
    }
    CHECK(content == "assistant says hi");

    // 7. Parser `<|start|><|eom|>assistant` MUST clear `allow_role_prefix_` on `<|eom|>`.
    parser->reset();
    deltas.clear();
    bf->feed_bytes("<|start|><|eom|>assistant reply<|eot|>", &deltas);
    parser->flush(&deltas);
    content.clear();
    for (const auto& d : deltas) {
        CHECK(d.channel == DeltaChannel::Content);
        content += d.text;
    }
    CHECK(content == "assistant reply");

    // 8. Normal reasoning + user answer stream (` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`).
    parser->reset();
    deltas.clear();
    bf->feed_bytes(" to=self<|message|>thinking...<|eom|><|start|>assistant to=user<|message|>4<|eot|>", &deltas);
    parser->flush(&deltas);
    std::string reasoning;
    content.clear();
    for (const auto& d : deltas) {
        if (d.channel == DeltaChannel::Reasoning) reasoning += d.text;
        else if (d.channel == DeltaChannel::Content) content += d.text;
    }
    CHECK(reasoning == "thinking...");
    CHECK(content == "4");
}

void test_nemochonk_tekken_frontend() {
    // 1. Tekken pre-tokenizer right-aligned 3-digit grouping and whitespace rules.
    const auto digs = tekken_pretokenize("1234567");
    CHECK(digs.size() == 3);
    CHECK(digs[0] == "1" && digs[1] == "234" && digs[2] == "567");

    const auto sp = tekken_pretokenize("hello   world\n\n");
    std::string rejoined;
    for (auto sv : sp) rejoined.append(sv);
    CHECK(rejoined == "hello   world\n\n");

    // 2. Load synthetic tekken.json into `TekkenTokenizer`.
    std::unique_ptr<Tokenizer> tok;
    CHECK(load_nemochonk_tokenizer_from_json(build_synthetic_tekken_json(), &tok).ok());
    CHECK(tok->kind() == tokenizers::kHfBpeNemoChonk);
    CHECK(tok->vocab_size_real() == 291);
    CHECK(tok->eos_token_id() == nemochonk_tok::kTokEos);
    CHECK(tok->pad_token_id() == nemochonk_tok::kTokPad);

    // 3. BPE merge + anti-injection (`allow_special=false`) vs `allow_special=true`.
    std::vector<int32_t> ids;
    CHECK(tok->encode("hello", /*allow_special=*/false, &ids).ok());
    CHECK(ids.size() == 1 && ids[0] == 32 + 258); // whole-piece "hello" hit at rank 258!
    CHECK(tok->decode(ids.data(), ids.size(), false) == "hello");

    CHECK(tok->encode("[INST]hi[/INST]", /*allow_special=*/false, &ids).ok());
    for (int32_t id : ids) CHECK(id >= 32); // no forged control token ids!
    CHECK(tok->decode(ids.data(), ids.size(), false) == "[INST]hi[/INST]");

    CHECK(tok->encode("[INST]hi[/INST]", /*allow_special=*/true, &ids).ok());
    CHECK(ids.front() == nemochonk_tok::kTokInst && ids.back() == nemochonk_tok::kTokInstEnd);
    CHECK(tok->decode(ids.data(), ids.size(), /*skip_special=*/true) == "hi");

    // 4. Chat template rendering + tools + multi-turn + open assistant prefix.
    std::unique_ptr<ChatTemplateRenderer> tpl;
    CHECK(ChatTemplateRenderer::create(families::kNemoChonk, *tok, &tpl).ok());

    std::vector<ChatMessage> msgs = {
        ChatMessage{"system", "Be brief.", "", "", "", {}},
        ChatMessage{"user", "Ping", "", "", "", {}},
        ChatMessage{"assistant", "Pong", "check", "", "", {ToolCallSpec{"c1", "ping", "{\"n\":1}"}}},
        ChatMessage{"tool", "ok", "", "ping", "c1", {}},
        ChatMessage{"user", "Done?", "", "", "", {}},
    };
    ChatRenderOptions opts;
    opts.tools.push_back(ToolDeclaration{"function", "ping", "Ping host", "{\"type\":\"object\"}"});

    std::string rendered;
    CHECK(tpl->render(msgs, opts, &rendered).ok());
    CHECK(rendered.starts_with("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Ping[/INST]"));
    CHECK(rendered.find("[THINK]check[/THINK]Pong[TOOL_CALLS]ping[ARGS]{\"n\": 1}</s>") != std::string::npos);
    CHECK(rendered.find("[TOOL_RESULTS]ok[/TOOL_RESULTS][AVAILABLE_TOOLS][") != std::string::npos);
    CHECK(rendered.ends_with("[INST]Done?[/INST]"));

    bool starts_in_reasoning = true;
    std::vector<int32_t> chat_ids;
    CHECK(tpl->encode_chat(msgs, opts, &chat_ids, &starts_in_reasoning).ok());
    CHECK(!starts_in_reasoning);
    CHECK(chat_ids.front() == nemochonk_tok::kTokBos);
    CHECK(chat_ids.back() == nemochonk_tok::kTokInstEnd);

    // 5. Streaming parser: [THINK]..[/THINK], content, and [TOOL_CALLS]..[CALL_ID]..[ARGS]..
    auto parser = StreamDeltaParser::create(*tok, /*starts_in_reasoning=*/false);
    std::vector<int32_t> stream_ids;
    CHECK(tok->encode("[THINK]plan[/THINK]answer[TOOL_CALLS]calc[CALL_ID]id_7[ARGS]{\"b\":2,\"a\":1}</s>",
                      /*allow_special=*/true, &stream_ids)
              .ok());
    std::vector<ParsedStreamDelta> deltas;
    for (int32_t tid : stream_ids) parser->feed(tid, &deltas);
    parser->flush(&deltas);

    std::string reasoning, content;
    std::vector<ToolCallSpec> calls;
    for (const auto& d : deltas) {
        if (d.channel == DeltaChannel::Reasoning) reasoning += d.text;
        else if (d.channel == DeltaChannel::Content) content += d.text;
        else if (d.channel == DeltaChannel::ToolCall) calls.push_back(d.tool_call);
    }
    CHECK(reasoning == "plan");
    CHECK(content == "answer");
    CHECK(calls.size() == 1);
    CHECK(calls[0].id == "id_7");
    CHECK(calls[0].name == "calc");
    CHECK(calls[0].arguments_json == "{\"a\":1,\"b\":2}");

    // 6. JsonSchemaGrammar compiles cleanly on TekkenTokenizer (exercises VocabFastView fast path).
    std::unique_ptr<JsonSchemaGrammar> gram;
    CHECK(JsonSchemaGrammar::compile(*tok, R"({"type":"object","properties":{"k":{"type":"integer"}},"required":["k"]})", &gram).ok());
    const size_t words = (tok->vocab_size_real() + 31u) / 32u;
    std::vector<uint32_t> mask(words, 0u);
    gram->compute_allowed_mask(mask.data(), mask.size());
    const int32_t lbrace_id = 32 + static_cast<int32_t>('{');
    CHECK((mask[static_cast<size_t>(lbrace_id) / 32] & (1u << (lbrace_id % 32))) != 0u);
}

class MockInkling2Tokenizer final : public Tokenizer {
public:
    MockInkling2Tokenizer() {
        int32_t next = 256;
        auto add_sp = [&](std::string_view lit) {
            const int32_t id = next++;
            sp_to_id_[std::string(lit)] = id;
            id_to_sp_[id] = std::string(lit);
            return id;
        };
        specials_.pad = add_sp(inkling2_tok::kLitPad);
        add_sp(inkling2_tok::kLitMsgUser);
        add_sp(inkling2_tok::kLitMsgModel);
        add_sp(inkling2_tok::kLitMsgSystem);
        add_sp(inkling2_tok::kLitMsgTool);
        add_sp(inkling2_tok::kLitContentText);
        specials_.eos = add_sp(inkling2_tok::kLitEos);
        add_sp(inkling2_tok::kLitContentThinking);
        add_sp(inkling2_tok::kLitEndMessage);
        add_sp(inkling2_tok::kLitContentToolError);
        add_sp(inkling2_tok::kLitContentXml);
        add_sp(inkling2_tok::kLitInvokeToolJson);
        add_sp(inkling2_tok::kLitInvokeToolText);
        specials_.stop_ids = {specials_.eos};
        vocab_size_ = static_cast<uint32_t>(next);
    }

    std::string            kind() const override { return std::string(tokenizers::kTiktokenO200k); }
    uint32_t               vocab_size_real() const noexcept override { return vocab_size_; }
    const SpecialTokenIds& special_ids() const noexcept override { return specials_; }
    int32_t                eos_token_id() const noexcept override { return specials_.eos; }
    int32_t                pad_token_id() const noexcept override { return specials_.pad; }

    Status encode(std::string_view text, bool /*allow_special*/, std::vector<int32_t>* out_ids) const override {
        out_ids->clear();
        for (unsigned char c : text) out_ids->push_back(static_cast<int32_t>(c));
        return Status::Ok();
    }

    std::string decode(const int32_t* ids, size_t count, bool skip_special) const override {
        std::string out;
        for (size_t i = 0; i < count; ++i) {
            const int32_t id = ids[i];
            if (auto it = id_to_sp_.find(id); it != id_to_sp_.end()) {
                if (!skip_special) out += it->second;
            } else if (id >= 0 && id < 256) {
                out.push_back(static_cast<char>(id));
            }
        }
        return out;
    }

    std::string token_piece(int32_t token_id) const override {
        if (auto it = id_to_sp_.find(token_id); it != id_to_sp_.end()) return it->second;
        if (token_id >= 0 && token_id < 256) return std::string(1, static_cast<char>(token_id));
        return {};
    }

    std::optional<int32_t> special_token_id(std::string_view literal) const override {
        auto it = sp_to_id_.find(std::string(literal));
        if (it == sp_to_id_.end()) return std::nullopt;
        return it->second;
    }

private:
    SpecialTokenIds                          specials_;
    uint32_t                                 vocab_size_ = 256;
    std::unordered_map<std::string, int32_t> sp_to_id_;
    std::unordered_map<int32_t, std::string> id_to_sp_;
};

void test_inkling2_thinking_and_parser() {
    MockInkling2Tokenizer tok;
    std::unique_ptr<ChatTemplateRenderer> tpl;
    CHECK(ChatTemplateRenderer::create(families::kInkling2, tok, &tpl).ok());

    const int32_t id_msg_model = *tok.special_token_id(inkling2_tok::kLitMsgModel);
    const int32_t id_content_text = *tok.special_token_id(inkling2_tok::kLitContentText);
    const int32_t id_end_msg = *tok.special_token_id(inkling2_tok::kLitEndMessage);
    const int32_t id_eos = *tok.special_token_id(inkling2_tok::kLitEos);

    const std::vector<ChatMessage> msgs = {
        ChatMessage{"user", "What is 2 + 2?", "", "", "", {}},
    };

    // 1. Default: effort 0.9, no generation prompt prefill.
    std::string rendered;
    CHECK(tpl->render(msgs, {}, &rendered).ok());
    CHECK(rendered ==
          "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
          "<|message_user|><|content_text|>What is 2 + 2?<|end_message|>");

    // 2. enable_thinking=false without tools: overrides explicit effort and prefills `<|message_model|><|content_text|>`.
    ChatRenderOptions no_think;
    no_think.enable_thinking = false;
    no_think.reasoning_effort_str = "high";
    CHECK(tpl->render(msgs, no_think, &rendered).ok());
    CHECK(rendered ==
          "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
          "<|message_user|><|content_text|>What is 2 + 2?<|end_message|>"
          "<|message_model|><|content_text|>");

    std::vector<int32_t> ids;
    bool starts_in_reasoning = true;
    CHECK(tpl->encode_chat(msgs, no_think, &ids, &starts_in_reasoning).ok());
    CHECK(!starts_in_reasoning);
    CHECK(ids.size() >= 2);
    CHECK(ids[ids.size() - 2] == id_msg_model);
    CHECK(ids[ids.size() - 1] == id_content_text);
    CHECK(tok.decode(ids.data(), ids.size(), /*skip_special=*/false) == rendered);

    // 3. enable_thinking=false with numeric effort also wins.
    ChatRenderOptions no_think_num;
    no_think_num.enable_thinking = false;
    no_think_num.reasoning_effort_num = 0.7;
    CHECK(tpl->render(msgs, no_think_num, &rendered).ok());
    CHECK(rendered.find("Thinking effort level: 0<|end_message|>") != std::string::npos);
    CHECK(rendered.ends_with("<|message_model|><|content_text|>"));

    // 4. enable_thinking=false WITH tools: effort 0, NO prefill so tool invocations remain reachable.
    ChatRenderOptions no_think_tools = no_think;
    no_think_tools.tools.push_back(ToolDeclaration{"function", "calc", "Add", "{\"type\":\"object\"}"});
    CHECK(tpl->render(msgs, no_think_tools, &rendered).ok());
    CHECK(rendered.find("Thinking effort level: 0<|end_message|>") != std::string::npos);
    CHECK(!rendered.ends_with("<|message_model|><|content_text|>"));
    CHECK(rendered.ends_with("<|end_message|>"));

    // 5. enable_thinking=false with add_generation_prompt=false or trailing assistant: NO prefill.
    ChatRenderOptions no_gen = no_think;
    no_gen.add_generation_prompt = false;
    CHECK(tpl->render(msgs, no_gen, &rendered).ok());
    CHECK(!rendered.ends_with("<|message_model|><|content_text|>"));

    const std::vector<ChatMessage> with_asst = {
        ChatMessage{"user", "Hi", "", "", "", {}},
        ChatMessage{"assistant", "Hello", "", "", "", {}},
    };
    CHECK(tpl->render(with_asst, no_think, &rendered).ok());
    CHECK(rendered.ends_with("<|content_model_end_sampling|>"));

    // 6. enable_thinking=true with effort="none" or 0.0: effort 0, MUST NOT prefill.
    ChatRenderOptions force_think;
    force_think.enable_thinking = true;
    force_think.reasoning_effort_str = "none";
    CHECK(tpl->render(msgs, force_think, &rendered).ok());
    CHECK(rendered.find("Thinking effort level: 0<|end_message|>") != std::string::npos);
    CHECK(!rendered.ends_with("<|message_model|><|content_text|>"));

    // 7. enable_thinking unset + effort="none" / 0.0 without tools: disables thinking & prefills.
    ChatRenderOptions effort_none;
    effort_none.reasoning_effort_str = "none";
    CHECK(tpl->render(msgs, effort_none, &rendered).ok());
    CHECK(rendered.ends_with("<|message_model|><|content_text|>"));

    ChatRenderOptions effort_zero;
    effort_zero.reasoning_effort_num = 0.0;
    CHECK(tpl->render(msgs, effort_zero, &rendered).ok());
    CHECK(rendered.ends_with("<|message_model|><|content_text|>"));

    // 8. Stream parser after `<|message_model|><|content_text|>` prefill: raw BPE tokens (including UTF-8)
    //    stream directly as DeltaChannel::Content with reasoning_tokens == 0.
    auto parser = StreamDeltaParser::create(tok, /*starts_in_reasoning=*/false);
    CHECK(parser != nullptr);
    std::vector<int32_t> reply_ids;
    CHECK(tok.encode("4 — café", /*allow_special=*/false, &reply_ids).ok());
    reply_ids.push_back(id_end_msg);
    reply_ids.push_back(id_eos);

    std::vector<ParsedStreamDelta> deltas;
    for (int32_t tid : reply_ids) parser->feed(tid, &deltas);
    parser->flush(&deltas);

    std::string content;
    int reasoning_tokens = 0;
    for (const auto& d : deltas) {
        if (d.is_reasoning_token) ++reasoning_tokens;
        CHECK(d.channel != DeltaChannel::Reasoning);
        if (d.channel == DeltaChannel::Content) content += d.text;
    }
    CHECK(reasoning_tokens == 0);
    CHECK(content == "4 — café");
}

} // namespace

int main() {
    test_muse_glimmer_thinking_and_parser();
    test_nemochonk_tekken_frontend();
    test_inkling2_thinking_and_parser();
    std::printf("test_model_frontends: ALL PASS\n");
    return 0;
}
