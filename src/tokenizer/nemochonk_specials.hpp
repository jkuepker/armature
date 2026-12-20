#pragma once

// src/tokenizer/nemochonk_specials.hpp — NemoChonk (Mistral Tekken v15) protocol literals and fixed control ids.
// Internal to `armature_tokenizer` (never exposed in `include/armature/`).

#include "armature/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

namespace armature::nemochonk_tok {

// Fixed control ids in tekken v15 layout. Any other control id ([THINK], [ARGS], [CALL_ID], ...) is resolved
// by literal from `Tokenizer::special_token_id`.
inline constexpr int32_t kTokUnk               = 0;  // <unk>
inline constexpr int32_t kTokBos               = 1;  // <s>
inline constexpr int32_t kTokEos               = 2;  // </s>
inline constexpr int32_t kTokInst              = 3;  // [INST]
inline constexpr int32_t kTokInstEnd           = 4;  // [/INST]
inline constexpr int32_t kTokAvailableTools    = 5;  // [AVAILABLE_TOOLS]
inline constexpr int32_t kTokAvailableToolsEnd = 6;  // [/AVAILABLE_TOOLS]
inline constexpr int32_t kTokToolResults       = 7;  // [TOOL_RESULTS]
inline constexpr int32_t kTokToolResultsEnd    = 8;  // [/TOOL_RESULTS]
inline constexpr int32_t kTokToolCalls         = 9;  // [TOOL_CALLS]
inline constexpr int32_t kTokImg               = 10; // [IMG]
inline constexpr int32_t kTokPad               = 11; // <pad>
inline constexpr int32_t kTokSystemPrompt      = 17; // [SYSTEM_PROMPT]
inline constexpr int32_t kTokSystemPromptEnd   = 18; // [/SYSTEM_PROMPT]

// Tekken v15 pre-tokenizer (`config.pattern`, JSON-unescaped).
inline constexpr std::string_view kTekkenPattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

struct ControlIds {
    int32_t unk                 = -1; // <unk>
    int32_t bos                 = -1; // <s>
    int32_t eos                 = -1; // </s>
    int32_t pad                 = -1; // <pad>
    int32_t inst                = -1; // [INST]
    int32_t inst_end            = -1; // [/INST]
    int32_t think               = -1; // [THINK]
    int32_t think_end           = -1; // [/THINK]
    int32_t tool_calls          = -1; // [TOOL_CALLS]
    int32_t args                = -1; // [ARGS]
    int32_t call_id             = -1; // [CALL_ID]
    int32_t system_prompt       = -1; // [SYSTEM_PROMPT]
    int32_t system_prompt_end   = -1; // [/SYSTEM_PROMPT]
    int32_t available_tools     = -1; // [AVAILABLE_TOOLS]
    int32_t available_tools_end = -1; // [/AVAILABLE_TOOLS]
    int32_t tool_results        = -1; // [TOOL_RESULTS]
    int32_t tool_results_end    = -1; // [/TOOL_RESULTS]
};

inline int32_t lookup_special(const Tokenizer& tok, std::string_view lit) {
    const std::optional<int32_t> id = tok.special_token_id(lit);
    return id.has_value() ? *id : -1;
}

inline ControlIds resolve_control_ids(const Tokenizer& tok) {
    ControlIds ids;
    ids.unk                 = lookup_special(tok, "<unk>");
    ids.bos                 = lookup_special(tok, "<s>");
    ids.eos                 = lookup_special(tok, "</s>");
    ids.pad                 = lookup_special(tok, "<pad>");
    ids.inst                = lookup_special(tok, "[INST]");
    ids.inst_end            = lookup_special(tok, "[/INST]");
    ids.think               = lookup_special(tok, "[THINK]");
    ids.think_end           = lookup_special(tok, "[/THINK]");
    ids.tool_calls          = lookup_special(tok, "[TOOL_CALLS]");
    ids.args                = lookup_special(tok, "[ARGS]");
    ids.call_id             = lookup_special(tok, "[CALL_ID]");
    ids.system_prompt       = lookup_special(tok, "[SYSTEM_PROMPT]");
    ids.system_prompt_end   = lookup_special(tok, "[/SYSTEM_PROMPT]");
    ids.available_tools     = lookup_special(tok, "[AVAILABLE_TOOLS]");
    ids.available_tools_end = lookup_special(tok, "[/AVAILABLE_TOOLS]");
    ids.tool_results        = lookup_special(tok, "[TOOL_RESULTS]");
    ids.tool_results_end    = lookup_special(tok, "[/TOOL_RESULTS]");
    return ids;
}

} // namespace armature::nemochonk_tok
