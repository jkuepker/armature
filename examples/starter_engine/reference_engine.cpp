// examples/starter_engine/reference_engine.cpp — Pure-CPU reference implementation of `armature::Engine`.

#include "reference_engine.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

namespace armature::example {

ReferenceTokenizer::ReferenceTokenizer() {
    specials_.bos      = kBos;
    specials_.eos      = kEos;
    specials_.pad      = kPad;
    specials_.stop_ids = {kEos};
}

Status ReferenceTokenizer::encode(std::string_view text,
                                  bool /*allow_special*/,
                                  std::vector<int32_t>* out_ids) const {
    if (!out_ids) return Status::Err(ErrorCode::InvalidArgument, "out_ids is null");
    out_ids->clear();
    out_ids->reserve(text.size());
    for (unsigned char c : text) {
        out_ids->push_back(static_cast<int32_t>(c));
    }
    return Status::Ok();
}

std::string ReferenceTokenizer::decode(const int32_t* ids, size_t count, bool skip_special) const {
    std::string out;
    if (!ids) return out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int32_t id = ids[i];
        if (id >= 0 && id < 256) {
            out.push_back(static_cast<char>(id));
        } else if (!skip_special) {
            out.append(token_piece(id));
        }
    }
    return out;
}

std::string ReferenceTokenizer::token_piece(int32_t token_id) const {
    if (token_id >= 0 && token_id < 256) return std::string(1, static_cast<char>(token_id));
    if (token_id == kBos) return "<|bos|>";
    if (token_id == kEos) return "<|eos|>";
    if (token_id == kPad) return "<|pad|>";
    return {};
}

std::optional<int32_t> ReferenceTokenizer::special_token_id(std::string_view literal) const {
    if (literal == "<|bos|>") return kBos;
    if (literal == "<|eos|>") return kEos;
    if (literal == "<|pad|>") return kPad;
    return std::nullopt;
}

Status ReferenceChatTemplate::render(const std::vector<ChatMessage>& messages,
                                     const ChatRenderOptions& opts,
                                     std::string* out_rendered) const {
    if (!out_rendered) return Status::Err(ErrorCode::InvalidArgument, "out_rendered is null");
    out_rendered->clear();
    for (const auto& m : messages) {
        out_rendered->append(m.role);
        out_rendered->append(": ");
        out_rendered->append(m.content);
        out_rendered->push_back('\n');
    }
    if (opts.add_generation_prompt) {
        out_rendered->append("assistant: ");
    }
    return Status::Ok();
}

Status ReferenceChatTemplate::encode_chat(const std::vector<ChatMessage>& messages,
                                          const ChatRenderOptions& opts,
                                          std::vector<int32_t>* out_ids,
                                          bool* out_starts_in_reasoning) const {
    std::string rendered;
    if (Status st = render(messages, opts, &rendered); !st.ok()) return st;
    if (out_starts_in_reasoning) *out_starts_in_reasoning = false;
    return tok_.encode(rendered, /*allow_special=*/false, out_ids);
}

ReferenceEngine::ReferenceEngine(const Tokenizer& tok, ReferenceEngineOptions opts)
    : tok_(tok), opts_(std::move(opts)) {}

Status ReferenceEngine::start() {
    ready_.store(true, std::memory_order_release);
    return Status::Ok();
}

void ReferenceEngine::stop() {
    ready_.store(false, std::memory_order_release);
}

bool ReferenceEngine::is_ready() const noexcept {
    return ready_.load(std::memory_order_acquire);
}

Status ReferenceEngine::submit(GenerationRequest req, TokenCallback on_event) {
    if (!is_ready()) {
        return Status::Err(ErrorCode::BackendError, "ReferenceEngine not started");
    }
    std::vector<int32_t> reply_ids;
    (void)tok_.encode(opts_.reply_text, /*allow_special=*/false, &reply_ids);

    const uint32_t max_tok = req.sampling.max_tokens > 0 ? req.sampling.max_tokens : 64u;
    const size_t emit_n = std::min<size_t>(reply_ids.size(), max_tok);

    prompt_tokens_total_.fetch_add(req.prompt_tokens.size(), std::memory_order_relaxed);
    gen_tokens_total_.fetch_add(emit_n, std::memory_order_relaxed);

    if (opts_.spec_enabled) {
        spec_drafts_.fetch_add(1, std::memory_order_relaxed);
        spec_proposed_.fetch_add(emit_n, std::memory_order_relaxed);
        spec_accepted_.fetch_add(emit_n, std::memory_order_relaxed);
    }

    bool cancelled = false;
    size_t emitted = 0;
    for (size_t i = 0; i < emit_n; ++i) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            break;
        }
        TokenStreamEvent ev;
        ev.token_ids = {reply_ids[i]};
        ++emitted;
        if (i + 1 == emit_n) {
            ev.finish_reason             = (emit_n < reply_ids.size()) ? FinishReason::Length : FinishReason::Stop;
            ev.metrics.prompt_tokens     = static_cast<uint32_t>(req.prompt_tokens.size());
            ev.metrics.completion_tokens = static_cast<uint32_t>(emitted);
            ev.metrics.prompt_ms         = 0.5;
            ev.metrics.decode_ms         = 1.0;
        }
        if (on_event) on_event(ev);
    }

    if (cancelled || emit_n == 0) {
        TokenStreamEvent ev;
        ev.finish_reason             = cancelled ? FinishReason::Cancelled : FinishReason::Stop;
        ev.metrics.prompt_tokens     = static_cast<uint32_t>(req.prompt_tokens.size());
        ev.metrics.completion_tokens = static_cast<uint32_t>(emitted);
        if (on_event) on_event(ev);
    }
    return Status::Ok();
}

Status ReferenceEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                             uint32_t top_k,
                                             PromptLogprobsResult* out) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "out is null");
    out->prompt_token_ids = prompt_tokens;
    out->rows.clear();
    out->rows.resize(prompt_tokens.size());
    out->eval_ms = 0.25;

    const uint32_t k = std::max<uint32_t>(1u, std::min<uint32_t>(top_k, 8u));
    for (size_t j = 1; j < prompt_tokens.size(); ++j) {
        auto& row = out->rows[j];
        const int32_t actual = prompt_tokens[j];
        row.push_back(LogprobEntry{actual, -0.1f, 1});
        for (uint32_t r = 2; r <= k; ++r) {
            const int32_t alt = (actual + static_cast<int32_t>(r)) % 256;
            row.push_back(LogprobEntry{alt, -0.5f * static_cast<float>(r), static_cast<int32_t>(r)});
        }
    }
    return Status::Ok();
}

PrometheusSnapshot ReferenceEngine::metrics_snapshot() const {
    PrometheusSnapshot s;
    s.metric_prefix           = opts_.metric_prefix;
    s.prompt_tokens_total     = prompt_tokens_total_.load(std::memory_order_relaxed);
    s.generation_tokens_total = gen_tokens_total_.load(std::memory_order_relaxed);
    s.spec_enabled            = opts_.spec_enabled;
    s.spec_drafts_total       = spec_drafts_.load(std::memory_order_relaxed);
    s.spec_draft_tokens_total = spec_proposed_.load(std::memory_order_relaxed);
    s.spec_accepted_total     = spec_accepted_.load(std::memory_order_relaxed);
    s.kv_pages_total          = 64;

    ExtraMetric ex;
    ex.name    = "starter_backend_ready";
    ex.type    = "gauge";
    ex.help    = "Whether the starter reference backend is ready.";
    ex.is_int  = true;
    ex.int_val = is_ready() ? 1u : 0u;
    s.extra_metrics.push_back(std::move(ex));
    return s;
}

std::vector<SlotStatus> ReferenceEngine::slots_status() const {
    std::vector<SlotStatus> slots(opts_.max_num_seqs);
    for (uint32_t i = 0; i < opts_.max_num_seqs; ++i) {
        slots[i].id = i;
    }
    return slots;
}

ServerInfo ReferenceEngine::server_info() const {
    ServerInfo info;
    info.model_id              = opts_.model_id;
    info.model_root            = "/virtual/reference";
    info.system_fingerprint    = "armature-ref-v0.1";
    info.git_sha               = "dev";
    info.weight_tier           = "reference-cpu";
    info.kv_dtype              = "bf16";
    info.spec_mode             = opts_.spec_enabled ? "reference_spec" : "off";
    info.model_family          = "reference";
    info.owned_by              = opts_.metric_prefix;
    info.bundle_format_version = 1;
    info.max_model_len         = 8192;
    info.max_num_seqs          = opts_.max_num_seqs;
    info.extra_fields.push_back(ExtraField{"backend_kind", "cpu_reference", false});
    info.extra_fields.push_back(ExtraField{"graph_capture", "false", true});
    return info;
}

} // namespace armature::example
