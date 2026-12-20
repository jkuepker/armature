// src/cache/scheduler.cpp — Continuous-batching logical request scheduler
// (decode-priority + chunked prefill).

#include "armature/cache.hpp"

#include <algorithm>
#include <mutex>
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

} // namespace armature::cache
