// src/runtime/dp_router_engine.cpp — Reusable load-aware, prefix-sticky DP=N Engine router.
//
// Lifetime contract: every wrapped token callback holds a `shared_ptr<SharedState>` (never a raw
// pointer into the router), so replicas that fire terminal events after the router was destroyed
// only touch state that is kept alive by the callback itself.

#include "armature/dp_router.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace armature {

namespace {

struct InFlightEntry {
    size_t                             replica_idx   = 0;
    uint64_t                           request_id    = 0;
    uint64_t                           prompt_tokens = 0;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
    std::atomic<bool>                  prefill_done{false};
    std::atomic<bool>                  released{false};

    InFlightEntry(size_t idx, uint64_t rid, uint64_t ptoks, std::shared_ptr<std::atomic<bool>> cf)
        : replica_idx(idx), request_id(rid), prompt_tokens(ptoks), cancel_flag(std::move(cf)) {}
};

constexpr size_t   kPrefixHistoryCapacity  = 64u;
constexpr uint64_t kWarmPrefixPrefillSlack = 1024u;

struct alignas(64) ReplicaCounters {
    std::atomic<uint32_t> active_requests{0};
    std::atomic<uint32_t> prefilling_requests{0};
    std::atomic<uint64_t> queued_prefill_tokens{0};
    std::atomic<uint64_t> active_context_tokens{0};
    std::atomic<uint64_t> routed_total{0};
};

// Fixed-size per-replica recent-prefix ring (protected by route_mu).
struct PrefixHistoryRing {
    std::array<uint64_t, kPrefixHistoryCapacity> hashes{};
    size_t                                       cursor = 0;
    size_t                                       count  = 0;

    bool contains(uint64_t h) const noexcept {
        for (size_t i = 0; i < count; ++i) {
            if (hashes[i] == h) return true;
        }
        return false;
    }
    void record(uint64_t h) noexcept {
        if (contains(h)) return;
        hashes[cursor] = h;
        cursor = (cursor + 1u) % kPrefixHistoryCapacity;
        if (count < kPrefixHistoryCapacity) ++count;
    }
};

double safe_finite_add(double acc, double val) noexcept {
    return std::isfinite(val) ? (acc + val) : acc;
}

bool ends_with(const std::string& s, const char* suffix) {
    const std::string suf(suffix);
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Routing state shared (via shared_ptr) between the router and every in-flight callback.
struct SharedRouterState {
    size_t                                                       num_replicas = 0;
    std::unique_ptr<ReplicaCounters[]>                           counters;
    std::vector<uint32_t>                                        max_num_seqs;
    uint32_t                                                     max_prefix_skew = 0;
    mutable std::mutex                                           route_mu;
    std::unordered_map<uint64_t, std::shared_ptr<InFlightEntry>> active_routes;
    std::vector<PrefixHistoryRing>                               prefix_history;
    uint64_t                                                     synthetic_req_id = 1; // guarded by route_mu
    std::atomic<uint64_t>                                        plp_tie_cursor{0};

    SharedRouterState(size_t n, uint32_t skew)
        : num_replicas(n),
          counters(n > 0 ? std::make_unique<ReplicaCounters[]>(n) : nullptr),
          max_num_seqs(n, 0u),
          max_prefix_skew(skew),
          prefix_history(n) {}

    static uint64_t load_score(const ReplicaCounters& c) noexcept {
        return static_cast<uint64_t>(c.active_requests.load(std::memory_order_acquire)) *
                   DpRouterEngine::kSlotLoadWeightTokens +
               c.queued_prefill_tokens.load(std::memory_order_acquire);
    }

    bool saturated(size_t idx, uint32_t active) const noexcept {
        return max_num_seqs[idx] > 0u && active >= max_num_seqs[idx];
    }

    // True when replica `cand` is strictly lighter than `best`.
    bool is_lighter(size_t cand, size_t best) const noexcept {
        const auto& cc = counters[cand];
        const auto& bc = counters[best];
        const uint32_t c_act = cc.active_requests.load(std::memory_order_acquire);
        const uint32_t b_act = bc.active_requests.load(std::memory_order_acquire);
        const bool c_sat = saturated(cand, c_act);
        const bool b_sat = saturated(best, b_act);
        if (c_sat != b_sat) return !c_sat;

        const uint64_t c_score = load_score(cc);
        const uint64_t b_score = load_score(bc);
        if (c_score != b_score) return c_score < b_score;

        const uint64_t c_pf = cc.queued_prefill_tokens.load(std::memory_order_acquire);
        const uint64_t b_pf = bc.queued_prefill_tokens.load(std::memory_order_acquire);
        if (c_pf != b_pf) return c_pf < b_pf;
        if (c_act != b_act) return c_act < b_act;
        return cc.active_context_tokens.load(std::memory_order_acquire) <
               bc.active_context_tokens.load(std::memory_order_acquire);
    }

    size_t least_loaded_from(size_t start_idx) const noexcept {
        if (num_replicas <= 1u) return 0u;
        const size_t start = start_idx % num_replicas;
        size_t best = start;
        for (size_t step = 1u; step < num_replicas; ++step) {
            const size_t idx = (start + step) % num_replicas;
            if (is_lighter(idx, best)) best = idx;
        }
        return best;
    }

    // Caller MUST hold route_mu.
    size_t select_for_request_locked(size_t preferred_idx, uint64_t prefix_hash) const noexcept {
        if (num_replicas <= 1u) return 0u;
        const size_t pref = preferred_idx % num_replicas;
        const size_t best = least_loaded_from(pref);
        if (best == pref) return pref;

        const auto& pc = counters[pref];
        const auto& bc = counters[best];
        const uint32_t pref_act = pc.active_requests.load(std::memory_order_acquire);
        const uint32_t best_act = bc.active_requests.load(std::memory_order_acquire);
        const bool pref_sat = saturated(pref, pref_act);
        const bool best_sat = saturated(best, best_act);
        if (pref_sat && !best_sat) return best;

        const uint64_t pref_pf = pc.queued_prefill_tokens.load(std::memory_order_acquire);
        const uint64_t best_pf = bc.queued_prefill_tokens.load(std::memory_order_acquire);
        const bool warm = (prefix_hash != 0u) && prefix_history[pref].contains(prefix_hash);
        const uint64_t skew_w = static_cast<uint64_t>(max_prefix_skew) * DpRouterEngine::kSlotLoadWeightTokens;

        const uint64_t best_act_skewed = static_cast<uint64_t>(best_act) + max_prefix_skew;
        if (warm && pref_act <= best_act_skewed) {
            if (pref_pf <= best_pf + skew_w + kWarmPrefixPrefillSlack) return pref;
        } else if (max_prefix_skew > 0u && pref_act <= best_act_skewed) {
            const uint64_t pref_score = static_cast<uint64_t>(pref_act) * DpRouterEngine::kSlotLoadWeightTokens + pref_pf;
            const uint64_t best_score = static_cast<uint64_t>(best_act) * DpRouterEngine::kSlotLoadWeightTokens + best_pf;
            if (pref_score <= best_score + skew_w) return pref;
        }
        return best;
    }

    // Lock-free prefill -> decode transition on the first streamed token.
    static void mark_prefill_complete(SharedRouterState& st, InFlightEntry& e) noexcept {
        if (e.prefill_done.exchange(true, std::memory_order_acq_rel)) return;
        if (e.replica_idx < st.num_replicas) {
            auto& c = st.counters[e.replica_idx];
            c.prefilling_requests.fetch_sub(1u, std::memory_order_acq_rel);
            c.queued_prefill_tokens.fetch_sub(e.prompt_tokens, std::memory_order_acq_rel);
        }
    }

    // Idempotent: the first caller wins, later callers are no-ops.
    static void release(SharedRouterState& st, const std::shared_ptr<InFlightEntry>& entry) noexcept {
        if (!entry) return;
        mark_prefill_complete(st, *entry);
        if (entry->released.exchange(true, std::memory_order_acq_rel)) return;
        if (entry->replica_idx < st.num_replicas) {
            auto& c = st.counters[entry->replica_idx];
            c.active_requests.fetch_sub(1u, std::memory_order_acq_rel);
            c.active_context_tokens.fetch_sub(entry->prompt_tokens, std::memory_order_acq_rel);
        }
        std::lock_guard<std::mutex> lk(st.route_mu);
        auto it = st.active_routes.find(entry->request_id);
        if (it != st.active_routes.end() && it->second == entry) {
            st.active_routes.erase(it);
        }
    }
};

} // namespace

struct DpRouterEngine::Impl {
    std::vector<std::unique_ptr<Engine>> replicas;
    std::vector<int32_t>                 device_ids;
    std::shared_ptr<SharedRouterState>   state;
    std::atomic<bool>                    stopped{false};

    Impl(std::vector<std::unique_ptr<Engine>> reps, std::vector<int32_t> dev_ids, uint32_t skew)
        : replicas(std::move(reps)),
          device_ids(std::move(dev_ids)),
          state(std::make_shared<SharedRouterState>(replicas.size(), skew)) {
        if (device_ids.size() != replicas.size()) {
            device_ids.resize(replicas.size());
            for (size_t i = 0; i < device_ids.size(); ++i) device_ids[i] = static_cast<int32_t>(i);
        }
        for (size_t i = 0; i < replicas.size(); ++i) {
            if (replicas[i]) state->max_num_seqs[i] = replicas[i]->server_info().max_num_seqs;
        }
    }
};

DpRouterEngine::DpRouterEngine(std::vector<std::unique_ptr<Engine>> replicas,
                               std::vector<int32_t> device_ids,
                               uint32_t max_prefix_skew)
    : impl_(std::make_unique<Impl>(std::move(replicas), std::move(device_ids), max_prefix_skew)) {}

DpRouterEngine::~DpRouterEngine() { stop(); }

Status DpRouterEngine::create_with_factory(const EngineConfig& base_cfg,
                                           const std::vector<int32_t>& device_ids,
                                           ReplicaFactory factory,
                                           std::unique_ptr<DpRouterEngine>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create_with_factory null out");
    }
    out->reset();
    if (!factory || device_ids.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create_with_factory invalid arguments");
    }
    if (device_ids.size() > 1u && base_cfg.tp_size > 1u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DpRouterEngine::create_with_factory: dp=" + std::to_string(device_ids.size()) +
                               " cannot be combined with tp_size=" + std::to_string(base_cfg.tp_size));
    }
    std::unordered_set<int32_t> seen;
    for (int32_t dev : device_ids) {
        if (dev < 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::create_with_factory: negative device_id " + std::to_string(dev));
        }
        if (!seen.insert(dev).second) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::create_with_factory: duplicate device_id " + std::to_string(dev));
        }
    }

    const size_t n = device_ids.size();
    std::vector<std::unique_ptr<Engine>> replicas(n);
    std::vector<Status> statuses(n, Status::Ok());
    std::vector<std::thread> workers;
    workers.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        workers.emplace_back([&, i]() {
            EngineConfig cfg = base_cfg;
            cfg.device_id = device_ids[i];
            cfg.dp_size   = static_cast<uint32_t>(n);
            if (n > 1u) {
                if (cfg.ram_cache_max_bytes > 0u) {
                    cfg.ram_cache_max_bytes = std::max<uint64_t>(
                        256ULL << 20, cfg.ram_cache_max_bytes / static_cast<uint64_t>(n));
                }
                if (!cfg.ssd_cache_dir.empty()) {
                    cfg.ssd_cache_dir =
                        (std::filesystem::path(cfg.ssd_cache_dir) / ("dp" + std::to_string(i))).string();
                    cfg.ssd_cache_max_bytes /= static_cast<uint64_t>(n);
                }
            }
            try {
                statuses[i] = factory(cfg, &replicas[i]);
            } catch (const std::exception& e) {
                statuses[i] = Status::Err(ErrorCode::BackendError, std::string("replica factory threw: ") + e.what());
            } catch (...) {
                statuses[i] = Status::Err(ErrorCode::BackendError, "replica factory threw");
            }
        });
    }
    for (auto& t : workers) t.join();

    for (size_t i = 0; i < n; ++i) {
        if (!statuses[i].ok() || !replicas[i]) {
            const Status err = !statuses[i].ok()
                ? Status::Err(statuses[i].code,
                              "DP replica " + std::to_string(i) + " (device " + std::to_string(device_ids[i]) +
                                  "): " + statuses[i].message)
                : Status::Err(ErrorCode::BackendError,
                              "DP replica " + std::to_string(i) + " (device " + std::to_string(device_ids[i]) +
                                  "): factory returned null engine");
            for (auto& r : replicas) {
                if (r) r->stop();
            }
            replicas.clear();
            return err;
        }
    }
    *out = std::make_unique<DpRouterEngine>(std::move(replicas), device_ids);
    return Status::Ok();
}

Status DpRouterEngine::create_with_factory(const EngineConfig& base_cfg,
                                           const std::vector<int32_t>& device_ids,
                                           ReplicaFactory factory,
                                           std::unique_ptr<Engine>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create_with_factory null out");
    }
    out->reset();
    std::unique_ptr<DpRouterEngine> dp;
    Status st = create_with_factory(base_cfg, device_ids, std::move(factory), &dp);
    if (!st.ok()) return st;
    *out = std::move(dp);
    return Status::Ok();
}

Status create_dp_engine(const EngineConfig& base_cfg,
                        const std::vector<int32_t>& device_ids,
                        DpRouterEngine::ReplicaFactory factory,
                        std::unique_ptr<Engine>* out) {
    return DpRouterEngine::create_with_factory(base_cfg, device_ids, std::move(factory), out);
}

Status DpRouterEngine::create_from_replicas(std::vector<std::unique_ptr<Engine>> replicas,
                                            std::unique_ptr<DpRouterEngine>* out,
                                            std::vector<int32_t> device_ids,
                                            uint32_t max_prefix_skew) {
    if (!out || replicas.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create_from_replicas requires non-empty replicas");
    }
    for (size_t i = 0; i < replicas.size(); ++i) {
        if (!replicas[i]) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::create_from_replicas null replica " + std::to_string(i));
        }
    }
    *out = std::make_unique<DpRouterEngine>(std::move(replicas), std::move(device_ids), max_prefix_skew);
    return Status::Ok();
}

uint64_t DpRouterEngine::hash_prompt_prefix(const std::vector<int32_t>& prompt_tokens,
                                            size_t max_prefix_tokens) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const size_t n = std::min(prompt_tokens.size(), max_prefix_tokens);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(prompt_tokens[i]);
        h ^= (v & 0xFFu);         h *= 1099511628211ULL;
        h ^= ((v >> 8) & 0xFFu);  h *= 1099511628211ULL;
        h ^= ((v >> 16) & 0xFFu); h *= 1099511628211ULL;
        h ^= ((v >> 24) & 0xFFu); h *= 1099511628211ULL;
    }
    h += 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

std::string DpRouterEngine::family() const {
    for (const auto& r : impl_->replicas) {
        if (r) return r->family();
    }
    return std::string();
}

Status DpRouterEngine::start() {
    const size_t n = impl_->replicas.size();
    if (n == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::start: no replicas");
    }
    for (size_t i = 0; i < n; ++i) {
        if (!impl_->replicas[i]) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::start: replica " + std::to_string(i) + " is null");
        }
    }
    impl_->stopped.store(false, std::memory_order_release);
    std::vector<Status> statuses(n, Status::Ok());
    std::vector<std::thread> workers;
    workers.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        workers.emplace_back([&, i]() { statuses[i] = impl_->replicas[i]->start(); });
    }
    for (auto& t : workers) t.join();
    for (size_t i = 0; i < n; ++i) {
        if (!statuses[i].ok()) {
            stop();
            return Status::Err(statuses[i].code,
                               "DpRouterEngine::start: replica " + std::to_string(i) + ": " + statuses[i].message);
        }
    }
    return Status::Ok();
}

void DpRouterEngine::stop() {
    if (impl_->stopped.exchange(true, std::memory_order_acq_rel)) return;
    const size_t n = impl_->replicas.size();
    if (n == 0) return;
    std::vector<std::thread> workers;
    workers.reserve(n > 0 ? n - 1 : 0);
    for (size_t i = 1; i < n; ++i) {
        workers.emplace_back([this, i]() {
            if (impl_->replicas[i]) impl_->replicas[i]->stop();
        });
    }
    if (impl_->replicas[0]) impl_->replicas[0]->stop();
    for (auto& t : workers) t.join();
}

bool DpRouterEngine::is_ready() const noexcept {
    if (impl_->replicas.empty()) return false;
    for (const auto& r : impl_->replicas) {
        if (!r || !r->is_ready()) return false;
    }
    return true;
}

Status DpRouterEngine::submit(GenerationRequest req, TokenCallback on_event) {
    if (impl_->replicas.empty()) {
        return Status::Err(ErrorCode::BackendError, "DpRouterEngine has no replicas");
    }
    const bool synthetic = (req.request_id == 0);
    if (!req.cancel_flag) {
        req.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    }

    const uint64_t prefix_hash  = hash_prompt_prefix(req.prompt_tokens, kDefaultPrefixTokens);
    const uint64_t prompt_tok_n = static_cast<uint64_t>(req.prompt_tokens.size());
    const size_t   preferred    = static_cast<size_t>(prefix_hash % static_cast<uint64_t>(impl_->replicas.size()));

    const std::shared_ptr<SharedRouterState> st = impl_->state;
    auto entry = std::make_shared<InFlightEntry>(0u, 0u, prompt_tok_n, req.cancel_flag);
    size_t chosen = 0;
    {
        std::lock_guard<std::mutex> lk(st->route_mu);
        if (synthetic) {
            do {
                req.request_id = st->synthetic_req_id++;
            } while (req.request_id == 0 || st->active_routes.find(req.request_id) != st->active_routes.end());
        } else if (st->active_routes.find(req.request_id) != st->active_routes.end()) {
            return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::submit duplicate active request_id");
        }
        // Selection and accounting happen under one lock: concurrent submits observe each other.
        chosen = st->select_for_request_locked(preferred, prefix_hash);
        entry->replica_idx = chosen;
        entry->request_id  = req.request_id;
        auto& c = st->counters[chosen];
        c.active_requests.fetch_add(1u, std::memory_order_acq_rel);
        c.prefilling_requests.fetch_add(1u, std::memory_order_acq_rel);
        c.queued_prefill_tokens.fetch_add(prompt_tok_n, std::memory_order_acq_rel);
        c.active_context_tokens.fetch_add(prompt_tok_n, std::memory_order_acq_rel);
        c.routed_total.fetch_add(1u, std::memory_order_relaxed);
        st->prefix_history[chosen].record(prefix_hash);
        st->active_routes.emplace(req.request_id, entry);
    }

    TokenCallback wrapped = [st, entry, cb = std::move(on_event)](const TokenStreamEvent& ev) {
        if (!entry->prefill_done.load(std::memory_order_relaxed) &&
            (!ev.token_ids.empty() || ev.finish_reason != FinishReason::None)) {
            SharedRouterState::mark_prefill_complete(*st, *entry);
        }
        // Release BEFORE the user callback so a terminal callback may immediately reuse the request_id.
        if (ev.finish_reason != FinishReason::None) {
            SharedRouterState::release(*st, entry);
        }
        if (cb) cb(ev);
    };

    Status sub = impl_->replicas[chosen]->submit(std::move(req), std::move(wrapped));
    if (!sub.ok()) {
        SharedRouterState::release(*st, entry);
    }
    return sub;
}

Status DpRouterEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                            uint32_t top_k,
                                            PromptLogprobsResult* out) {
    if (impl_->replicas.empty()) {
        return Status::Err(ErrorCode::BackendError, "DpRouterEngine has no replicas");
    }
    const std::shared_ptr<SharedRouterState> st = impl_->state;
    const uint64_t ptoks = static_cast<uint64_t>(prompt_tokens.size());
    size_t chosen = 0;
    {
        std::lock_guard<std::mutex> lk(st->route_mu);
        const size_t tie = static_cast<size_t>(
            st->plp_tie_cursor.fetch_add(1u, std::memory_order_relaxed) % impl_->replicas.size());
        chosen = st->least_loaded_from(tie);
        auto& c = st->counters[chosen];
        c.active_requests.fetch_add(1u, std::memory_order_acq_rel);
        c.prefilling_requests.fetch_add(1u, std::memory_order_acq_rel);
        c.queued_prefill_tokens.fetch_add(ptoks, std::memory_order_acq_rel);
        c.active_context_tokens.fetch_add(ptoks, std::memory_order_acq_rel);
    }
    struct Scope {
        std::shared_ptr<SharedRouterState> st;
        size_t   idx;
        uint64_t ptoks;
        ~Scope() {
            auto& c = st->counters[idx];
            c.active_requests.fetch_sub(1u, std::memory_order_acq_rel);
            c.prefilling_requests.fetch_sub(1u, std::memory_order_acq_rel);
            c.queued_prefill_tokens.fetch_sub(ptoks, std::memory_order_acq_rel);
            c.active_context_tokens.fetch_sub(ptoks, std::memory_order_acq_rel);
        }
    } scope{st, chosen, ptoks};
    return impl_->replicas[chosen]->eval_prompt_logprobs(prompt_tokens, top_k, out);
}

Status DpRouterEngine::set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) {
    Status first_err = Status::Ok();
    for (auto& r : impl_->replicas) {
        if (!r) continue;
        Status s = r->set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
        if (!s.ok() && first_err.ok()) first_err = std::move(s);
    }
    return first_err;
}

PrometheusSnapshot DpRouterEngine::metrics_snapshot() const {
    PrometheusSnapshot agg;
    bool first = true;
    for (const auto& r : impl_->replicas) {
        if (!r) continue;
        const PrometheusSnapshot s = r->metrics_snapshot();
        if (first) {
            agg = s;
            first = false;
            continue;
        }
        agg.requests_running         += s.requests_running;
        agg.requests_waiting         += s.requests_waiting;
        agg.prompt_tokens_total      += s.prompt_tokens_total;
        agg.generation_tokens_total  += s.generation_tokens_total;
        agg.prefix_cache_hits_total  += s.prefix_cache_hits_total;
        agg.prefix_cache_queries_tot += s.prefix_cache_queries_tot;
        agg.spec_enabled              = agg.spec_enabled || s.spec_enabled;
        agg.spec_draft_tokens_total  += s.spec_draft_tokens_total;
        agg.spec_accepted_total      += s.spec_accepted_total;
        agg.spec_drafts_total        += s.spec_drafts_total;
        agg.suffix_draft_tokens_tot  += s.suffix_draft_tokens_tot;
        agg.suffix_accepted_tot      += s.suffix_accepted_tot;
        agg.ssd_cache_hits_total     += s.ssd_cache_hits_total;
        agg.ssd_cache_read_bytes_tot += s.ssd_cache_read_bytes_tot;
        agg.ssd_cache_read_secs_tot   = safe_finite_add(agg.ssd_cache_read_secs_tot, s.ssd_cache_read_secs_tot);
        agg.kv_pages_used            += s.kv_pages_used;
        agg.kv_pages_total           += s.kv_pages_total;
        agg.gpu_step_seconds_sum      = safe_finite_add(agg.gpu_step_seconds_sum, s.gpu_step_seconds_sum);
        agg.gpu_step_count           += s.gpu_step_count;
        if (s.ple_gather_seconds >= 0.0 && std::isfinite(s.ple_gather_seconds)) {
            agg.ple_gather_seconds = (agg.ple_gather_seconds < 0.0) ? s.ple_gather_seconds
                                                                    : (agg.ple_gather_seconds + s.ple_gather_seconds);
        }
        for (const ExtraMetric& m : s.extra_metrics) {
            ExtraMetric* hit = nullptr;
            for (ExtraMetric& a : agg.extra_metrics) {
                if (a.name == m.name && a.labels == m.labels) { hit = &a; break; }
            }
            if (!hit) {
                agg.extra_metrics.push_back(m);
            } else if (m.type == "counter" || ends_with(m.name, "_bytes")) {
                hit->int_val += m.int_val;
                hit->value    = safe_finite_add(hit->value, m.value);
            }
        }
    }
    // Replace any replica-reported dp_size with the router's authoritative gauge.
    agg.extra_metrics.erase(
        std::remove_if(agg.extra_metrics.begin(), agg.extra_metrics.end(),
                       [](const ExtraMetric& m) { return m.name == "dp_size"; }),
        agg.extra_metrics.end());
    ExtraMetric dp_m;
    dp_m.name    = "dp_size";
    dp_m.type    = "gauge";
    dp_m.help    = "Number of data-parallel engine replicas.";
    dp_m.is_int  = true;
    dp_m.int_val = impl_->replicas.size();
    dp_m.value   = static_cast<double>(impl_->replicas.size());
    agg.extra_metrics.push_back(std::move(dp_m));
    return agg;
}

std::vector<SlotStatus> DpRouterEngine::slots_status() const {
    std::vector<SlotStatus> out;
    for (size_t i = 0; i < impl_->replicas.size(); ++i) {
        if (!impl_->replicas[i]) continue;
        auto s = impl_->replicas[i]->slots_status();
        out.reserve(out.size() + s.size());
        for (auto& slot : s) {
            slot.id += static_cast<uint32_t>(i) * kSlotReplicaStride;
            out.push_back(slot);
        }
    }
    return out;
}

ServerInfo DpRouterEngine::server_info() const {
    ServerInfo info;
    bool first = true;
    uint32_t total_seqs = 0;
    uint32_t min_len    = 0;
    bool any_ssd        = false;
    for (const auto& r : impl_->replicas) {
        if (!r) continue;
        const ServerInfo ri = r->server_info();
        if (first) {
            info  = ri;
            first = false;
        }
        total_seqs += ri.max_num_seqs;
        if (ri.max_model_len > 0u) {
            min_len = (min_len == 0u) ? ri.max_model_len : std::min(min_len, ri.max_model_len);
        }
        any_ssd = any_ssd || ri.ssd_cache_on;
    }
    if (first) return info;
    info.max_num_seqs  = total_seqs;
    info.max_model_len = (min_len > 0u) ? min_len : info.max_model_len;
    info.ssd_cache_on  = any_ssd;
    info.dp_size       = static_cast<uint32_t>(impl_->replicas.size());
    return info;
}

bool DpRouterEngine::cancel(uint64_t request_id) {
    std::shared_ptr<InFlightEntry> entry;
    {
        std::lock_guard<std::mutex> lk(impl_->state->route_mu);
        auto it = impl_->state->active_routes.find(request_id);
        if (it == impl_->state->active_routes.end()) return false;
        entry = it->second;
    }
    if (entry && entry->cancel_flag) {
        entry->cancel_flag->store(true, std::memory_order_release);
    }
    return true;
}

std::optional<size_t> DpRouterEngine::replica_for_request(uint64_t request_id) const {
    std::lock_guard<std::mutex> lk(impl_->state->route_mu);
    auto it = impl_->state->active_routes.find(request_id);
    if (it == impl_->state->active_routes.end()) return std::nullopt;
    return it->second->replica_idx;
}

DpHealthSnapshot DpRouterEngine::health() const {
    DpHealthSnapshot h;
    h.ready           = is_ready();
    h.dp_size         = impl_->replicas.size();
    h.active_requests = total_active_requests();
    for (const auto& r : impl_->replicas) {
        if (r) h.waiting_requests += r->metrics_snapshot().requests_waiting;
    }
    return h;
}

uint32_t DpRouterEngine::max_model_len() const { return server_info().max_model_len; }

size_t DpRouterEngine::dp_size() const noexcept { return impl_->replicas.size(); }

const std::vector<int32_t>& DpRouterEngine::device_ids() const noexcept { return impl_->device_ids; }

uint32_t DpRouterEngine::active_requests(size_t replica_idx) const noexcept {
    if (replica_idx >= impl_->state->num_replicas) return 0;
    return impl_->state->counters[replica_idx].active_requests.load(std::memory_order_acquire);
}

uint64_t DpRouterEngine::total_active_requests() const noexcept {
    uint64_t total = 0;
    for (size_t i = 0; i < impl_->state->num_replicas; ++i) {
        total += impl_->state->counters[i].active_requests.load(std::memory_order_acquire);
    }
    return total;
}

uint64_t DpRouterEngine::routed_count(size_t replica_idx) const noexcept {
    if (replica_idx >= impl_->state->num_replicas) return 0;
    return impl_->state->counters[replica_idx].routed_total.load(std::memory_order_acquire);
}

ServerInfo DpRouterEngine::replica_server_info(size_t replica_idx) const {
    if (replica_idx >= impl_->replicas.size() || !impl_->replicas[replica_idx]) return {};
    return impl_->replicas[replica_idx]->server_info();
}

PrometheusSnapshot DpRouterEngine::replica_metrics_snapshot(size_t replica_idx) const {
    if (replica_idx >= impl_->replicas.size() || !impl_->replicas[replica_idx]) return {};
    return impl_->replicas[replica_idx]->metrics_snapshot();
}

} // namespace armature
