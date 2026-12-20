#pragma once

// examples/starter_engine/reference_engine.hpp — Minimal pure-CPU starter backend (~200 LOC).
// Demonstrates everything a third-party GPU backend implements to mount onto `armature::core`.

#include "armature/engine.hpp"
#include "armature/registry.hpp"
#include "armature/tokenizer.hpp"

#include <atomic>
#include <string>
#include <vector>

namespace armature::example {

// Minimal byte-level tokenizer (tokens 0..255 = raw bytes, 256 = BOS, 257 = EOS, 258 = PAD).
class ReferenceTokenizer final : public Tokenizer {
public:
    static constexpr int32_t kBos = 256;
    static constexpr int32_t kEos = 257;
    static constexpr int32_t kPad = 258;
    static constexpr uint32_t kVocabSize = 259;

    ReferenceTokenizer();

    std::string            kind() const override { return std::string(tokenizers::kByteMock); }
    uint32_t               vocab_size_real() const noexcept override { return kVocabSize; }
    const SpecialTokenIds& special_ids() const noexcept override { return specials_; }
    int32_t                eos_token_id() const noexcept override { return kEos; }
    int32_t                pad_token_id() const noexcept override { return kPad; }

    Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override;
    std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const override;
    std::string token_piece(int32_t token_id) const override;
    std::optional<int32_t> special_token_id(std::string_view literal) const override;

private:
    SpecialTokenIds specials_;
};

class ReferenceChatTemplate final : public ChatTemplateRenderer {
public:
    explicit ReferenceChatTemplate(const Tokenizer& tok) : tok_(tok) {}

    Status render(const std::vector<ChatMessage>& messages,
                  const ChatRenderOptions& opts,
                  std::string* out_rendered) const override;

    Status encode_chat(const std::vector<ChatMessage>& messages,
                       const ChatRenderOptions& opts,
                       std::vector<int32_t>* out_ids,
                       bool* out_starts_in_reasoning) const override;

private:
    const Tokenizer& tok_;
};

struct ReferenceEngineOptions {
    std::string model_id      = "armature-reference-0.1";
    std::string metric_prefix = "reference";
    std::string reply_text    = "Hello from Armature reference engine.";
    bool        spec_enabled  = false;
    uint32_t    max_num_seqs  = 8;
};

class ReferenceEngine final : public Engine {
public:
    explicit ReferenceEngine(const Tokenizer& tok, ReferenceEngineOptions opts = {});

    std::string family() const override { return "reference"; }
    Status      start() override;
    void        stop() override;
    bool        is_ready() const noexcept override;

    Status submit(GenerationRequest req, TokenCallback on_event) override;
    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override;

    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

private:
    const Tokenizer&       tok_;
    ReferenceEngineOptions opts_;
    std::atomic<bool>      ready_{false};
    std::atomic<uint64_t>  prompt_tokens_total_{0};
    std::atomic<uint64_t>  gen_tokens_total_{0};
    std::atomic<uint64_t>  spec_drafts_{0};
    std::atomic<uint64_t>  spec_proposed_{0};
    std::atomic<uint64_t>  spec_accepted_{0};
};

} // namespace armature::example
