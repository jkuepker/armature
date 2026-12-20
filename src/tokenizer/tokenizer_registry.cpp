// src/tokenizer/tokenizer_registry.cpp — Open string-keyed Tokenizer::load and
// ChatTemplateRenderer::create factories (zero closed enums).

#include "tokenizer_internal.hpp"
#include "armature/registry.hpp"

#include <mutex>
#include <string>
#include <unordered_map>

namespace armature {
namespace {

std::mutex& tok_reg_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<std::string, TokenizerFactory>& tokenizer_registry() {
    static std::unordered_map<std::string, TokenizerFactory> reg;
    return reg;
}

std::unordered_map<std::string, TemplateFactory>& template_registry() {
    static std::unordered_map<std::string, TemplateFactory> reg;
    return reg;
}

} // namespace

void register_tokenizer_kind(std::string kind, TokenizerFactory factory) {
    if (kind.empty() || !factory) return;
    std::lock_guard<std::mutex> lk(tok_reg_mu());
    tokenizer_registry()[std::move(kind)] = std::move(factory);
}

void register_chat_template(std::string family, TemplateFactory factory) {
    if (family.empty() || !factory) return;
    std::lock_guard<std::mutex> lk(tok_reg_mu());
    template_registry()[std::move(family)] = std::move(factory);
}

Status Tokenizer::load(const TokenizerLoadSpec& spec, std::unique_ptr<Tokenizer>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "Tokenizer::load out pointer is null");
    }
    TokenizerFactory custom;
    {
        std::lock_guard<std::mutex> lk(tok_reg_mu());
        auto it = tokenizer_registry().find(spec.kind);
        if (it != tokenizer_registry().end()) custom = it->second;
    }
    if (custom) {
        return custom(spec, out);
    }
    if (spec.kind == tokenizers::kTiktokenO200k) {
        return load_inkling2_tokenizer(spec.dir, out);
    }
    if (spec.kind == tokenizers::kTiktokenQwen4 || spec.kind == tokenizers::kHfBpeQwen4) {
        return load_qwen4_tokenizer(spec.kind, spec.dir, out);
    }
    if (spec.kind == tokenizers::kHfBpeDeepSeekV41) {
        return load_deepseek_v41_tokenizer(spec.dir, out);
    }
    if (spec.kind == tokenizers::kHfBpeMuseGlimmer) {
        return load_muse_glimmer_tokenizer(spec.dir, out);
    }
    if (spec.kind == tokenizers::kHfBpeNemoChonk) {
        return load_nemochonk_tokenizer(spec.dir, out);
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "Tokenizer::load: unknown tokenizer kind '" + spec.kind + "'");
}

Status ChatTemplateRenderer::create(std::string_view family,
                                    const Tokenizer& tokenizer,
                                    std::unique_ptr<ChatTemplateRenderer>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "ChatTemplateRenderer::create out pointer is null");
    }
    TemplateFactory custom;
    {
        std::lock_guard<std::mutex> lk(tok_reg_mu());
        auto it = template_registry().find(std::string(family));
        if (it != template_registry().end()) custom = it->second;
    }
    if (custom) {
        return custom(tokenizer, out);
    }
    if (family == families::kInkling2) {
        return create_inkling2_chat_template(tokenizer, out);
    }
    if (family == families::kQwen4) {
        return create_qwen4_chat_template(tokenizer, out);
    }
    if (family == families::kDeepSeekV41) {
        return create_deepseek_v41_chat_template(tokenizer, out);
    }
    if (family == families::kMuseGlimmer) {
        return create_muse_glimmer_chat_template(tokenizer, out);
    }
    if (family == families::kNemoChonk) {
        return create_nemochonk_chat_template(tokenizer, out);
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "ChatTemplateRenderer::create: unknown family '" + std::string(family) + "'");
}

} // namespace armature
