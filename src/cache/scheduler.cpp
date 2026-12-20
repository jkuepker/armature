// src/cache/scheduler.cpp — Continuous-batching logical request scheduler
// (decode-priority + chunked prefill).

#include "armature/cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

namespace armature::cache {

struct Scheduler::Impl {
    SchedulerConfig cfg;
    mutable std::mutex mu;
    std::vector<bool>             used;
    std::vector<ScheduledRequest> slots;
    uint32_t                      running = 0;

    explicit Impl(SchedulerConfig c) : cfg(c) {
        if (cfg.max_num_seqs == 0) cfg.max_num_seqs = 1;
        if (cfg.prefill_chunk == 0) cfg.prefill_chunk = 2048;
        if (cfg.busy_chunk == 0) cfg.busy_chunk = cfg.prefill_chunk;
        used.assign(cfg.max_num_seqs, false);
        slots.resize(cfg.max_num_seqs);
    }
};

Scheduler::Scheduler(SchedulerConfig cfg) : impl_(std::make_unique<Impl>(cfg)) {}
Scheduler::~Scheduler() = default;

Status Scheduler::admit(uint64_t request_id,
                        uint32_t prompt_tokens,
                        uint32_t cached_tokens,
                        uint32_t max_tokens,
                        uint32_t* out_slot_id) {
    if (!out_slot_id) {
        return Status::Err(ErrorCode::InvalidArgument, "Scheduler::admit out_slot_id is null");
    }
    if (prompt_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "Scheduler::admit prompt_tokens == 0");
    }
    if (prompt_tokens > impl_->cfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "prompt exceeds max_model_len");
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    for (uint32_t i = 0; i < impl_->cfg.max_num_seqs; ++i) {
        if (!impl_->used[i]) {
            impl_->used[i] = true;
            ScheduledRequest& r = impl_->slots[i];
            r.request_id    = request_id;
            r.slot_id       = i;
            r.prompt_tokens = prompt_tokens;
            r.cached_tokens = std::min(cached_tokens, prompt_tokens);
            r.computed_pos  = r.cached_tokens;
            r.max_tokens    = max_tokens;
            r.decoded_count = 0;
            r.is_prefilling = (r.computed_pos < r.prompt_tokens);
            impl_->running++;
            *out_slot_id = i;
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::Busy, "all scheduler slots are busy");
}

StepPlan Scheduler::next_step() const {
    StepPlan plan;
    std::lock_guard<std::mutex> lk(impl_->mu);

    // Collect decoding slots first (decode-priority).
    for (uint32_t i = 0; i < impl_->cfg.max_num_seqs; ++i) {
        if (impl_->used[i] && !impl_->slots[i].is_prefilling) {
            plan.decode_slots.push_back(i);
        }
    }

    // Pick first prefilling slot with chunk budget (busy_chunk when decoding is active).
    const uint32_t chunk_cap = plan.decode_slots.empty() ? impl_->cfg.prefill_chunk : impl_->cfg.busy_chunk;
    for (uint32_t i = 0; i < impl_->cfg.max_num_seqs; ++i) {
        if (impl_->used[i] && impl_->slots[i].is_prefilling) {
            const ScheduledRequest& r = impl_->slots[i];
            const uint32_t remaining = (r.prompt_tokens > r.computed_pos) ? (r.prompt_tokens - r.computed_pos) : 0;
            if (remaining > 0) {
                plan.prefill_slot   = static_cast<int32_t>(i);
                plan.prefill_start  = r.computed_pos;
                plan.prefill_tokens = std::min(remaining, chunk_cap);
                break;
            }
        }
    }
    return plan;
}

void Scheduler::advance_prefill(uint32_t slot_id, uint32_t tokens_done) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (slot_id >= impl_->cfg.max_num_seqs || !impl_->used[slot_id]) return;
    ScheduledRequest& r = impl_->slots[slot_id];
    r.computed_pos = std::min(r.prompt_tokens, r.computed_pos + tokens_done);
    if (r.computed_pos >= r.prompt_tokens) {
        r.is_prefilling = false;
    }
}

void Scheduler::advance_decode(uint32_t slot_id, uint32_t tokens_emitted) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (slot_id >= impl_->cfg.max_num_seqs || !impl_->used[slot_id]) return;
    ScheduledRequest& r = impl_->slots[slot_id];
    r.decoded_count += tokens_emitted;
    r.computed_pos  += tokens_emitted;
}

void Scheduler::finish(uint32_t slot_id) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (slot_id >= impl_->cfg.max_num_seqs || !impl_->used[slot_id]) return;
    impl_->used[slot_id] = false;
    impl_->slots[slot_id] = ScheduledRequest{};
    if (impl_->running > 0) impl_->running--;
}

uint32_t Scheduler::running_count() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->running;
}

uint32_t Scheduler::waiting_count() const noexcept {
    return 0;
}

bool Scheduler::slot_active(uint32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return slot_id < impl_->cfg.max_num_seqs && impl_->used[slot_id];
}

std::vector<ScheduledRequest> Scheduler::active_requests() const {
    std::vector<ScheduledRequest> out;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (uint32_t i = 0; i < impl_->cfg.max_num_seqs; ++i) {
        if (impl_->used[i]) out.push_back(impl_->slots[i]);
    }
    return out;
}

// =====================================================================================================
// ContinuousBatchScheduler — production request lifecycle scheduler (GPU-free; KV via SchedulerKVBackend)
// =====================================================================================================

std::atomic<uint32_t>& global_inflight_burst_submits() noexcept {
    static std::atomic<uint32_t> counter{0u};
    return counter;
}
std::atomic<uint32_t>& global_inflight_tokenizing() noexcept {
    static std::atomic<uint32_t> counter{0u};
    return counter;
}
std::atomic<uint64_t>& global_burst_coalesce_waits() noexcept {
    static std::atomic<uint64_t> counter{0u};
    return counter;
}

struct ContinuousBatchScheduler::Impl {
    struct ActiveSlot {
        uint32_t          slot_id  = 0;
        bool              occupied = false;
        SeqPhase          phase    = SeqPhase::Idle;
        uint32_t          seq_id   = 0;
        GenerationRequest req{};
        TokenCallback     on_event{};
        uint32_t          seq_len        = 0; // KV rows committed
        uint32_t          prefill_cursor = 0;
        int32_t           last_token     = 0;
        bool              has_restored_draft_state   = false;
        bool              draft_state_valid          = false;
        bool              pending_snapshot           = false;
        uint32_t          decode_steps_since_prefill = 0;
        uint32_t          max_ring_offset            = 0;
        uint32_t          prefill_skips              = 0;
        std::vector<int32_t> generated_tokens;
        RequestMetrics    metrics{};
        std::chrono::steady_clock::time_point t_admit{};
        std::chrono::steady_clock::time_point t_prefill_done{};
    };
    struct WaitingEntry {
        GenerationRequest req;
        TokenCallback     on_event;
    };
    struct PendingCallback {
        TokenCallback    cb;
        TokenStreamEvent ev;
    };

    EngineConfig        cfg;
    SchedulerKVBackend& kv;
    SchedulerHooks      hooks;

    mutable std::mutex       mu;
    std::vector<ActiveSlot>  slots;
    std::deque<WaitingEntry> waiting;
    uint32_t                 next_seq_id = 1;
    uint32_t                 max_chunk_rows_override = 0;
    std::vector<uint32_t>    prefill_order;

    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> generation_tokens_total{0};
    std::atomic<uint64_t> prefix_cache_hits_total{0};
    std::atomic<uint64_t> prefix_cache_queries_tot{0};
    std::atomic<uint64_t> spec_draft_tokens_total{0};
    std::atomic<uint64_t> spec_accepted_total{0};
    std::atomic<uint64_t> spec_drafts_total{0};
    std::atomic<uint64_t> suffix_draft_tokens_tot{0};
    std::atomic<uint64_t> suffix_accepted_tot{0};
    std::atomic<uint64_t> gpu_step_ns_sum{0};
    std::atomic<uint64_t> gpu_step_count{0};

    Impl(const EngineConfig& c, SchedulerKVBackend& k, SchedulerHooks h)
        : cfg(c), kv(k), hooks(std::move(h)) {
        hooks.resume_granularity = std::max<uint32_t>(1u, hooks.resume_granularity);
        max_chunk_rows_override  = hooks.max_chunk_rows;
        const uint32_t max_seqs  = std::max<uint32_t>(1u, cfg.max_num_seqs);
        slots.resize(max_seqs);
        prefill_order.reserve(max_seqs);
        for (uint32_t i = 0; i < max_seqs; ++i) slots[i].slot_id = i;
    }

    bool is_stop_token(const SamplingParams& sp, int32_t tok, uint32_t cur_gen_len) const noexcept {
        if (sp.ignore_eos || cur_gen_len < sp.min_tokens) return false;
        for (int32_t eos : hooks.eos_token_ids) {
            if (tok == eos) return true;
        }
        for (int32_t sid : sp.stop_token_ids) {
            if (tok == sid) return true;
        }
        return false;
    }

    void set_seq_len_locked(ActiveSlot& s, uint32_t len) {
        s.seq_len = len;
        kv.set_seq_len(s.seq_id, len);
    }

    // Preserves prefix-cache integrity on short requests: capture the deferred snapshot BEFORE release.
    void finish_slot_locked(ActiveSlot& s, FinishReason reason) {
        if (s.pending_snapshot && reason != FinishReason::Cancelled && reason != FinishReason::Error &&
            !s.req.prompt_tokens.empty() && s.max_ring_offset <= hooks.ring_margin) {
            (void)kv.capture_prompt_snapshot(s.seq_id, s.req.prompt_tokens.data(),
                                             static_cast<uint32_t>(s.req.prompt_tokens.size()),
                                             s.draft_state_valid);
        }
        if (s.seq_id != 0) kv.release_slot(s.seq_id);
        s.occupied                   = false;
        s.phase                      = SeqPhase::Idle;
        s.seq_id                     = 0;
        s.seq_len                    = 0;
        s.prefill_cursor             = 0;
        s.last_token                 = 0;
        s.has_restored_draft_state   = false;
        s.draft_state_valid          = false;
        s.pending_snapshot           = false;
        s.decode_steps_since_prefill = 0;
        s.max_ring_offset            = 0;
        s.generated_tokens.clear();
        s.on_event = nullptr;
    }

    // Finish `s`, queueing its terminal callback (fired by the caller once the lock is dropped).
    void fail_or_finish_locked(ActiveSlot& s, FinishReason reason, const std::string& msg,
                               std::vector<PendingCallback>* out) {
        TokenCallback  cb = std::move(s.on_event);
        RequestMetrics m  = s.metrics;
        finish_slot_locked(s, reason);
        if (cb) {
            TokenStreamEvent ev{};
            ev.finish_reason = reason;
            ev.metrics       = m;
            ev.error_message = msg;
            out->push_back(PendingCallback{std::move(cb), std::move(ev)});
        }
    }
};

ContinuousBatchScheduler::ContinuousBatchScheduler(const EngineConfig& cfg,
                                                   SchedulerKVBackend& kv,
                                                   SchedulerHooks hooks)
    : impl_(std::make_unique<Impl>(cfg, kv, std::move(hooks))) {}

ContinuousBatchScheduler::~ContinuousBatchScheduler() = default;

void ContinuousBatchScheduler::set_eos_token_ids(std::vector<int32_t> ids) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->hooks.eos_token_ids = std::move(ids);
}

void ContinuousBatchScheduler::set_max_chunk_rows(uint32_t max_chunk_rows) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->max_chunk_rows_override = max_chunk_rows;
}

uint32_t ContinuousBatchScheduler::max_chunk_rows() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return (impl_->max_chunk_rows_override > 0u) ? impl_->max_chunk_rows_override : impl_->cfg.prefill_chunk;
}

Status ContinuousBatchScheduler::enqueue(GenerationRequest req, TokenCallback on_event) {
    if (req.prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "enqueue: prompt_tokens cannot be empty");
    }
    if (req.prompt_tokens.size() > impl_->cfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "enqueue: prompt_tokens exceeds max_model_len");
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->waiting.push_back(Impl::WaitingEntry{std::move(req), std::move(on_event)});
    return Status::Ok();
}

Status ContinuousBatchScheduler::schedule_next_step(SchedulerStepPlan* out_plan) {
    if (out_plan == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "schedule_next_step: out_plan is null");
    }
    out_plan->prefill_tasks.clear();
    out_plan->decode_tasks.clear();

    Impl& I = *impl_;
    std::vector<Impl::PendingCallback> fire;
    {
        std::lock_guard<std::mutex> lk(I.mu);

        // 1. External cancellation of active slots.
        for (auto& s : I.slots) {
            if (!s.occupied) continue;
            if (s.req.cancel_flag && s.req.cancel_flag->load(std::memory_order_relaxed)) {
                I.fail_or_finish_locked(s, FinishReason::Cancelled, std::string(), &fire);
            }
        }

        // 2. Admit waiting requests into free slots.
        for (auto& s : I.slots) {
            if (s.occupied) continue;
            while (!I.waiting.empty()) {
                Impl::WaitingEntry we = std::move(I.waiting.front());
                I.waiting.pop_front();

                if (we.req.cancel_flag && we.req.cancel_flag->load(std::memory_order_relaxed)) {
                    if (we.on_event) {
                        TokenStreamEvent ev{};
                        ev.finish_reason = FinishReason::Cancelled;
                        fire.push_back(Impl::PendingCallback{std::move(we.on_event), std::move(ev)});
                    }
                    continue;
                }

                uint32_t seq_id = I.next_seq_id++;
                if (I.next_seq_id == 0) I.next_seq_id = 1; // 0 is the "no sequence" sentinel
                if (seq_id == 0) seq_id = I.next_seq_id++;
                Status st = I.kv.acquire_slot(seq_id);
                if (!st.ok()) {
                    I.waiting.push_front(std::move(we));
                    break;
                }

                const uint32_t prompt_len = static_cast<uint32_t>(we.req.prompt_tokens.size());
                SchedulerPrefixMatch match{};
                if (I.cfg.enable_prefix_cache) {
                    I.prefix_cache_queries_tot.fetch_add(1, std::memory_order_relaxed);
                    Status lst = I.kv.lookup_and_restore(seq_id, we.req.prompt_tokens.data(), prompt_len, &match);
                    // Backend contract: matched_tokens < prompt_len. Anything else is treated as a miss.
                    if (lst.ok() && match.matched_tokens > 0 && match.matched_tokens < prompt_len) {
                        I.prefix_cache_hits_total.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        match = SchedulerPrefixMatch{};
                        I.kv.set_seq_len(seq_id, 0);
                    }
                }

                s.occupied                   = true;
                s.phase                      = SeqPhase::Prefilling;
                s.seq_id                     = seq_id;
                s.req                        = std::move(we.req);
                s.on_event                   = std::move(we.on_event);
                s.seq_len                    = match.matched_tokens;
                s.prefill_cursor             = match.matched_tokens;
                s.last_token                 = s.req.prompt_tokens.back();
                s.has_restored_draft_state   = match.has_draft_state;
                s.draft_state_valid          = false;
                s.pending_snapshot           = false;
                s.decode_steps_since_prefill = 0;
                s.max_ring_offset            = 0;
                s.prefill_skips              = 0;
                s.generated_tokens.clear();
                s.metrics                    = RequestMetrics{};
                s.metrics.prompt_tokens      = prompt_len;
                s.metrics.cached_tokens      = match.matched_tokens;
                s.metrics.ssd_load_ms        = match.ssd_load_ms;
                s.metrics.ssd_read_bytes     = match.ssd_read_bytes;
                s.t_admit                    = std::chrono::steady_clock::now();
                s.t_prefill_done             = s.t_admit;
                I.prompt_tokens_total.fetch_add(prompt_len, std::memory_order_relaxed);
                break;
            }
        }

        // 3. Decode tasks.
        for (auto& s : I.slots) {
            if (!s.occupied || s.phase != SeqPhase::Decoding) continue;
            if (s.req.sampling.max_tokens == 0) {
                I.fail_or_finish_locked(s, FinishReason::Length, std::string(), &fire);
                continue;
            }
            Status cap_st = I.kv.ensure_capacity(s.seq_id, s.seq_len + 1u);
            if (!cap_st.ok()) {
                I.fail_or_finish_locked(s, FinishReason::Error, cap_st.message, &fire);
                continue;
            }
            DecodeTask dt{};
            dt.slot_id    = s.slot_id;
            dt.seq_id     = s.seq_id;
            dt.request_id = s.req.request_id;
            dt.last_token = s.last_token;
            dt.pos0       = s.seq_len;
            dt.sampling   = s.req.sampling;
            out_plan->decode_tasks.push_back(std::move(dt));
        }

        // 4. Chunked prefill tasks.
        const SchedulerHooks& hk = I.hooks;
        const bool     is_busy = !out_plan->decode_tasks.empty() && !I.cfg.strict_rows_exact;
        const uint32_t eff_prefill_chunk =
            std::max<uint32_t>(1u, (I.max_chunk_rows_override > 0u) ? I.max_chunk_rows_override : I.cfg.prefill_chunk);
        const uint32_t eff_busy_chunk =
            std::max<uint32_t>(1u, std::min<uint32_t>(I.cfg.busy_chunk, eff_prefill_chunk));

        uint32_t waiting_prefills        = 0;
        uint64_t total_remaining_prefill = 0;
        uint32_t first_waiting_prompt_len = 0;
        for (const auto& s : I.slots) {
            if (!s.occupied || s.phase != SeqPhase::Prefilling) continue;
            const uint32_t plen = static_cast<uint32_t>(s.req.prompt_tokens.size());
            const uint32_t rem  = (plen > s.prefill_cursor) ? (plen - s.prefill_cursor) : 0u;
            if (rem > 0u) {
                if (waiting_prefills == 0u) first_waiting_prompt_len = plen;
                ++waiting_prefills;
                total_remaining_prefill += rem;
            }
        }

        uint32_t max_chunk_per_slot = is_busy ? eff_busy_chunk : eff_prefill_chunk;
        if (hk.pack_whole_prompts) {
            // Packed bursts keep the full chunk; only a single giant prompt next to interactive decodes throttles.
            const bool single_giant_busy = is_busy && waiting_prefills == 1u &&
                                           first_waiting_prompt_len > eff_prefill_chunk &&
                                           total_remaining_prefill > eff_busy_chunk;
            max_chunk_per_slot = single_giant_busy ? eff_busy_chunk : eff_prefill_chunk;
        }
        uint32_t remaining_budget = is_busy ? max_chunk_per_slot : std::numeric_limits<uint32_t>::max();

        I.prefill_order.clear();
        int32_t aged_idx = -1;
        if (hk.pack_whole_prompts) {
            for (size_t i = 0; i < I.slots.size(); ++i) {
                const auto& s = I.slots[i];
                if (!s.occupied || s.phase != SeqPhase::Prefilling) continue;
                if (s.prefill_skips >= ContinuousBatchScheduler::kMaxPrefillSkips &&
                    (aged_idx < 0 || s.t_admit < I.slots[static_cast<size_t>(aged_idx)].t_admit)) {
                    aged_idx = static_cast<int32_t>(i);
                }
            }
            if (aged_idx >= 0) I.prefill_order.push_back(static_cast<uint32_t>(aged_idx));
        }
        for (size_t i = 0; i < I.slots.size(); ++i) {
            if (static_cast<int32_t>(i) != aged_idx) I.prefill_order.push_back(static_cast<uint32_t>(i));
        }

        for (const uint32_t si : I.prefill_order) {
            auto& s = I.slots[si];
            if (!s.occupied || s.phase != SeqPhase::Prefilling) continue;

            const uint32_t prompt_len = static_cast<uint32_t>(s.req.prompt_tokens.size());
            const uint32_t rem = (prompt_len > s.prefill_cursor) ? (prompt_len - s.prefill_cursor) : 0u;
            if (rem == 0) continue;

            if (is_busy && remaining_budget == 0u) {
                if (hk.pack_whole_prompts) ++s.prefill_skips;
                continue;
            }
            // Never splinter a prompt across two steps just to top off the budget once a task is packed.
            if (hk.pack_whole_prompts && is_busy && !out_plan->prefill_tasks.empty() && rem > remaining_budget) {
                ++s.prefill_skips;
                continue;
            }
            s.prefill_skips = 0;

            const uint32_t cap = std::min<uint32_t>(max_chunk_per_slot, remaining_budget);
            uint32_t chunk = rem;
            if (rem > cap) {
                if (hk.balanced_chunks && cap >= 256u) {
                    const uint32_t n_chunks = (rem + cap - 1u) / cap;
                    chunk = (rem + n_chunks - 1u) / n_chunks;
                } else {
                    chunk = cap;
                }
                // Non-final chunks end on the family's absolute resume grid.
                const uint32_t g = hk.resume_granularity;
                if (g > 1u) {
                    const uint32_t end_g = ((s.prefill_cursor + chunk) / g) * g;
                    if (end_g > s.prefill_cursor) chunk = end_g - s.prefill_cursor;
                }
                // Never leave a non-final remainder in [1, min_pass_rows).
                const uint32_t mp = hk.min_pass_rows;
                if (mp > 0 && rem > chunk && (rem - chunk) < mp && chunk > mp) {
                    const uint32_t adjust = mp - (rem - chunk);
                    if (chunk > adjust) chunk -= adjust;
                }
            }
            if (chunk == 0) chunk = std::min<uint32_t>(rem, cap > 0 ? cap : 1u);

            Status cap_st = I.kv.ensure_capacity(s.seq_id, s.prefill_cursor + chunk);
            if (!cap_st.ok()) {
                I.fail_or_finish_locked(s, FinishReason::Error, cap_st.message, &fire);
                continue;
            }

            PrefillTask pt{};
            pt.slot_id                  = s.slot_id;
            pt.seq_id                   = s.seq_id;
            pt.request_id               = s.req.request_id;
            pt.token_ids                = s.req.prompt_tokens.data();
            pt.prompt_len               = prompt_len;
            pt.chunk_start              = s.prefill_cursor;
            pt.chunk_tokens             = chunk;
            pt.is_final_chunk           = ((s.prefill_cursor + chunk) == prompt_len);
            pt.has_restored_draft_state = s.has_restored_draft_state;
            out_plan->prefill_tasks.push_back(pt);

            if (is_busy) remaining_budget = (remaining_budget >= chunk) ? (remaining_budget - chunk) : 0u;
        }
    }

    for (auto& pc : fire) pc.cb(pc.ev);
    return Status::Ok();
}

Status ContinuousBatchScheduler::complete_prefill_chunk(uint32_t slot_id,
                                                        uint32_t chunk_tokens,
                                                        int32_t first_sampled_token,
                                                        bool draft_state_valid) {
    Impl& I = *impl_;
    bool finished_prefill = false;
    std::vector<Impl::PendingCallback> fire;
    {
        std::lock_guard<std::mutex> lk(I.mu);
        if (slot_id >= I.slots.size() || !I.slots[slot_id].occupied ||
            I.slots[slot_id].phase != SeqPhase::Prefilling) {
            return Status::Err(ErrorCode::InvalidArgument, "complete_prefill_chunk: slot not prefilling");
        }
        auto& s = I.slots[slot_id];
        const uint32_t prompt_len = static_cast<uint32_t>(s.req.prompt_tokens.size());
        const uint64_t sum = static_cast<uint64_t>(s.prefill_cursor) + chunk_tokens;
        s.prefill_cursor = static_cast<uint32_t>(std::min<uint64_t>(prompt_len, sum));
        I.set_seq_len_locked(s, s.prefill_cursor);

        if (s.prefill_cursor >= prompt_len) {
            s.t_prefill_done = std::chrono::steady_clock::now();
            s.metrics.prompt_ms = std::chrono::duration<double, std::milli>(s.t_prefill_done - s.t_admit).count();
            s.draft_state_valid          = draft_state_valid;
            s.decode_steps_since_prefill = 0;
            s.max_ring_offset            = 0;
            if (I.hooks.defer_prompt_snapshot) {
                s.pending_snapshot = I.cfg.enable_prefix_cache;
            } else if (I.cfg.enable_prefix_cache) {
                (void)I.kv.capture_prompt_snapshot(s.seq_id, s.req.prompt_tokens.data(), prompt_len,
                                                   draft_state_valid);
            }
            s.phase = SeqPhase::Decoding;
            finished_prefill = true;

            if (s.req.sampling.max_tokens == 0) {
                I.fail_or_finish_locked(s, FinishReason::Length, std::string(), &fire);
            }
        }
    }
    if (!fire.empty()) {
        for (auto& pc : fire) pc.cb(pc.ev);
        return Status::Ok();
    }
    if (finished_prefill && first_sampled_token >= 0) {
        return commit_decode_tokens(slot_id, &first_sampled_token, 1);
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::commit_decode_tokens(uint32_t slot_id,
                                                      const int32_t* accepted_tokens,
                                                      uint32_t num_tokens,
                                                      uint32_t spec_proposed,
                                                      uint32_t spec_accepted,
                                                      bool from_suffix_automaton,
                                                      uint32_t ring_rows_written) {
    if (accepted_tokens == nullptr || num_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "commit_decode_tokens: empty token burst");
    }
    Impl& I = *impl_;
    TokenCallback    cb_to_call;
    TokenStreamEvent ev{};
    uint32_t         deferred_seq_id = 0;
    uint32_t         deferred_slot   = 0;

    {
        std::lock_guard<std::mutex> lk(I.mu);
        if (slot_id >= I.slots.size() || !I.slots[slot_id].occupied ||
            I.slots[slot_id].phase != SeqPhase::Decoding) {
            return Status::Err(ErrorCode::InvalidArgument, "commit_decode_tokens: slot not decoding");
        }
        auto& s = I.slots[slot_id];
        const uint32_t prev_completion_tokens = s.metrics.completion_tokens;

        if (spec_proposed > 0) {
            s.metrics.spec_proposed += spec_proposed;
            s.metrics.spec_accepted += spec_accepted;
            s.metrics.spec_steps    += 1;
            I.spec_draft_tokens_total.fetch_add(spec_proposed, std::memory_order_relaxed);
            I.spec_accepted_total.fetch_add(spec_accepted, std::memory_order_relaxed);
            I.spec_drafts_total.fetch_add(1, std::memory_order_relaxed);
            if (from_suffix_automaton) {
                I.suffix_draft_tokens_tot.fetch_add(spec_proposed, std::memory_order_relaxed);
                I.suffix_accepted_tot.fetch_add(spec_accepted, std::memory_order_relaxed);
            }
        }

        FinishReason finish = FinishReason::None;
        for (uint32_t i = 0; i < num_tokens; ++i) {
            const int32_t  tok          = accepted_tokens[i];
            const uint32_t next_gen_len = s.metrics.completion_tokens + 1u;
            const bool     is_stop      = I.is_stop_token(s.req.sampling, tok, next_gen_len);

            s.generated_tokens.push_back(tok);
            s.last_token                = tok;
            s.metrics.completion_tokens = next_gen_len;
            ev.token_ids.push_back(tok);
            I.generation_tokens_total.fetch_add(1, std::memory_order_relaxed);

            if (is_stop) {
                finish = FinishReason::Stop;
                break;
            }
            if (s.metrics.completion_tokens >= s.req.sampling.max_tokens) {
                finish = FinishReason::Length;
                break;
            }
            if (static_cast<uint64_t>(s.metrics.prompt_tokens) + s.metrics.completion_tokens >= I.cfg.max_model_len) {
                finish = FinishReason::Length;
                break;
            }
        }

        // Track ring-margin consumption so a deferred prompt snapshot stays within `ring_margin` rows.
        if (prev_completion_tokens >= 1u) {
            s.decode_steps_since_prefill += 1u;
            uint32_t step_ring_rows = num_tokens;
            if (ring_rows_written > 0u) {
                step_ring_rows = std::max<uint32_t>(ring_rows_written, num_tokens);
            } else if (spec_proposed > 0u) {
                step_ring_rows = spec_proposed + 1u;
            }
            const uint32_t prev_off = prev_completion_tokens - 1u; // rows written past the prompt before this step
            s.max_ring_offset = std::max<uint32_t>(s.max_ring_offset, prev_off + step_ring_rows);
        }

        // The latest sampled token has been emitted but not yet forwarded into KV: rows [0, P + C - 1) are in KV.
        const uint32_t expected_kv_len = s.metrics.prompt_tokens +
            ((s.metrics.completion_tokens > 0u) ? (s.metrics.completion_tokens - 1u) : 0u);
        if (s.seq_len < expected_kv_len) I.set_seq_len_locked(s, expected_kv_len);

        s.metrics.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - s.t_prefill_done).count();

        ev.finish_reason = finish;
        cb_to_call       = s.on_event;

        if (finish != FinishReason::None) {
            ev.metrics = s.metrics;
            cb_to_call = std::move(s.on_event);
            I.finish_slot_locked(s, finish);
        } else if (s.pending_snapshot && prev_completion_tokens >= 1u && !s.req.prompt_tokens.empty()) {
            const uint32_t committed_after_prompt =
                (expected_kv_len > s.metrics.prompt_tokens) ? (expected_kv_len - s.metrics.prompt_tokens) : 0u;
            const bool trigger =
                (s.decode_steps_since_prefill >= I.hooks.deferred_min_steps) ||
                (s.max_ring_offset >= I.hooks.deferred_min_ring_offset) ||
                ((committed_after_prompt + I.hooks.next_verify_rows) > I.hooks.ring_margin);
            if (trigger) {
                s.pending_snapshot = false;
                if (s.max_ring_offset <= I.hooks.ring_margin) {
                    deferred_seq_id = s.seq_id;
                    deferred_slot   = s.slot_id;
                }
            }
        }
    }

    // Deliver tokens FIRST (zero snapshot stall on TTFT), then run the deferred capture.
    if (cb_to_call) cb_to_call(ev);
    if (deferred_seq_id != 0) {
        std::lock_guard<std::mutex> lk(I.mu);
        auto& s = I.slots[deferred_slot];
        if (s.occupied && s.seq_id == deferred_seq_id && !s.req.prompt_tokens.empty()) {
            (void)I.kv.capture_prompt_snapshot(s.seq_id, s.req.prompt_tokens.data(),
                                               static_cast<uint32_t>(s.req.prompt_tokens.size()),
                                               s.draft_state_valid);
        }
    }
    return Status::Ok();
}

void ContinuousBatchScheduler::record_gpu_step_time(double step_seconds) noexcept {
    if (step_seconds > 0.0) {
        impl_->gpu_step_ns_sum.fetch_add(static_cast<uint64_t>(step_seconds * 1e9), std::memory_order_relaxed);
    }
    impl_->gpu_step_count.fetch_add(1, std::memory_order_relaxed);
}

PrometheusSnapshot ContinuousBatchScheduler::metrics_snapshot() const {
    const Impl& I = *impl_;
    PrometheusSnapshot snap{};
    {
        std::lock_guard<std::mutex> lk(I.mu);
        uint64_t running = 0;
        for (const auto& s : I.slots) {
            if (s.occupied) ++running;
        }
        snap.requests_running = running;
        snap.requests_waiting = static_cast<uint64_t>(I.waiting.size());
    }
    snap.prompt_tokens_total      = I.prompt_tokens_total.load(std::memory_order_relaxed);
    snap.generation_tokens_total  = I.generation_tokens_total.load(std::memory_order_relaxed);
    snap.prefix_cache_hits_total  = I.prefix_cache_hits_total.load(std::memory_order_relaxed);
    snap.prefix_cache_queries_tot = I.prefix_cache_queries_tot.load(std::memory_order_relaxed);
    snap.spec_enabled             = (I.cfg.spec.mode != SpecMode::Off);
    snap.spec_draft_tokens_total  = I.spec_draft_tokens_total.load(std::memory_order_relaxed);
    snap.spec_accepted_total      = I.spec_accepted_total.load(std::memory_order_relaxed);
    snap.spec_drafts_total        = I.spec_drafts_total.load(std::memory_order_relaxed);
    snap.suffix_draft_tokens_tot  = I.suffix_draft_tokens_tot.load(std::memory_order_relaxed);
    snap.suffix_accepted_tot      = I.suffix_accepted_tot.load(std::memory_order_relaxed);
    snap.ssd_cache_hits_total     = I.kv.ssd_hits_total();
    snap.ssd_cache_read_bytes_tot = I.kv.ssd_read_bytes_total();
    snap.ssd_cache_read_secs_tot  = I.kv.ssd_read_seconds_total();
    snap.kv_pages_used            = I.kv.pages_used();
    snap.kv_pages_total           = I.kv.pages_total();
    snap.gpu_step_seconds_sum     = static_cast<double>(I.gpu_step_ns_sum.load(std::memory_order_relaxed)) * 1e-9;
    snap.gpu_step_count           = I.gpu_step_count.load(std::memory_order_relaxed);
    return snap;
}

std::vector<SlotStatus> ContinuousBatchScheduler::slots_status() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<SlotStatus> out;
    out.reserve(impl_->slots.size());
    for (const auto& s : impl_->slots) {
        SlotStatus st{};
        st.id             = s.slot_id;
        st.is_processing  = s.occupied;
        st.n_ctx          = impl_->cfg.max_model_len;
        st.prompt_tokens  = s.occupied ? s.metrics.prompt_tokens : 0u;
        st.cached_tokens  = s.occupied ? s.metrics.cached_tokens : 0u;
        st.decoded_tokens = s.occupied ? s.metrics.completion_tokens : 0u;
        out.push_back(st);
    }
    return out;
}

uint32_t ContinuousBatchScheduler::num_running() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    uint32_t cnt = 0;
    for (const auto& s : impl_->slots) {
        if (s.occupied) ++cnt;
    }
    return cnt;
}

uint32_t ContinuousBatchScheduler::num_waiting() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return static_cast<uint32_t>(impl_->waiting.size());
}

bool ContinuousBatchScheduler::has_work() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->waiting.empty()) return true;
    for (const auto& s : impl_->slots) {
        if (s.occupied) return true;
    }
    return false;
}

} // namespace armature::cache
