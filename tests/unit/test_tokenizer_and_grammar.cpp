// tests/unit/test_tokenizer_and_grammar.cpp — Open string-keyed registration,
// UTF-8 stream parser buffering, JSON canonicalization, and JsonSchemaGrammar tests.

#include "armature/registry.hpp"
#include "armature/tokenizer.hpp"
#include "reference_engine.hpp"
#include "reference_engine.cpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "../test_check.hpp"
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace armature;

int main() {
    // 1. Open registration of custom third-party tokenizer & chat template (zero armature edits).
    register_tokenizer_kind("custom_ext_tok", [](const TokenizerLoadSpec&, std::unique_ptr<Tokenizer>* out) {
        *out = std::make_unique<example::ReferenceTokenizer>();
        return Status::Ok();
    });
    register_chat_template("custom_ext_family", [](const Tokenizer& tok, std::unique_ptr<ChatTemplateRenderer>* out) {
        *out = std::make_unique<example::ReferenceChatTemplate>(tok);
        return Status::Ok();
    });

    std::unique_ptr<Tokenizer> tok;
    CHECK(Tokenizer::load({"custom_ext_tok", ""}, &tok).ok());
    CHECK(tok && tok->kind() == tokenizers::kByteMock);

    std::unique_ptr<ChatTemplateRenderer> tpl;
    CHECK(ChatTemplateRenderer::create("custom_ext_family", *tok, &tpl).ok());

    std::string rendered;
    CHECK(tpl->render({ChatMessage{"user", "hi", "", "", "", {}}}, {}, &rendered).ok());
    CHECK(rendered == "user: hi\nassistant: ");

    // 2. UTF-8 multi-byte buffering across token boundaries in default PassthroughContentParser.
    auto parser = StreamDeltaParser::create(*tok, /*starts_in_reasoning=*/false);
    std::vector<int32_t> utf8_ids;
    // "🚀" = F0 9F 9A 80
    CHECK(tok->encode("\xF0\x9F\x9A\x80", false, &utf8_ids).ok());
    CHECK(utf8_ids.size() == 4);
    std::vector<ParsedStreamDelta> deltas;
    parser->feed(utf8_ids[0], &deltas);
    parser->feed(utf8_ids[1], &deltas);
    parser->feed(utf8_ids[2], &deltas);
    CHECK(deltas.empty()); // Incomplete UTF-8 sequence must be buffered, never emitted broken!
    parser->feed(utf8_ids[3], &deltas);
    CHECK(deltas.size() == 1 && deltas[0].channel == DeltaChannel::Content && deltas[0].text == "\xF0\x9F\x9A\x80");

    // 3. JSON canonicalization.
    std::string canon;
    CHECK(detail::canonicalize_json(" { \"b\" : 1 , \"a\" : [ 2 , 3 ] } ", true, &canon).ok());
    CHECK(canon == "{\"a\":[2,3],\"b\":1}");

    // 4. JsonSchemaGrammar compile & mask generation against custom tokenizer.
    std::unique_ptr<JsonSchemaGrammar> gram;
    CHECK(JsonSchemaGrammar::compile(*tok, R"({"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]})", &gram).ok());
    const size_t words = (tok->vocab_size_real() + 31u) / 32u;
    std::vector<uint32_t> mask(words, 0u);
    gram->compute_allowed_mask(mask.data(), mask.size());
    // '{' (ASCII 123) must be allowed at the start of a JSON object.
    CHECK((mask[123 / 32] & (1u << (123 % 32))) != 0u);

    std::printf("test_tokenizer_and_grammar: ALL PASS\n");
    return 0;
}
