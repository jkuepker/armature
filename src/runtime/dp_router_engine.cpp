// src/runtime/dp_router_engine.cpp — Reusable prefix-sticky + least-loaded DP=N Engine router.

#include "armature/dp_router.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

namespace armature {

namespace {

struct InFlightEntry {
    size_t                             replica_idx = 0;
    uint64_t                           request_id  = 0;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
    std::atomic<bool>                  released{false};

    InFlightEntry(size_t idx, uint64_t rid, std::shared_ptr<std::atomic<bool>> cf)
        : replica_idx(idx), request_id(rid), cancel_flag(std::move(cf)) {}
};

} // namespace

struct DpRouterEngine::Impl {
    std::vector<std::unique_ptr<Engine>> replicas;
    std::vector<int32_t>                 device_ids;
    uint32_t                             max_prefix_skew = 0;

    std::vector<std::atomic<uint32_t>> active_counts;
    mutable std::mutex                 route_mu;
    std::unordered_map<uint64_t, std::shared_ptr<InFlightEntry>> in_flight;
    std::atomic<uint64_t>              synthetic_req_id{1};

    Impl(std::vector<std::unique_ptr<Engine>> reps,
         std::vector<int32_t> dev_ids,
         uint32_t skew)
        : replicas(std::move(reps)),
          device_ids(std::move(dev_ids)),
          max_prefix_skew(skew),
          active_counts(replicas.size()) {
        if (device_ids.size() != replicas.size()) {
            device_ids.resize(replicas.size());
            for (size_t i = 0; i < device_ids.size(); ++i) {
                device_ids[i] = static_cast<int32_t>(i);
            }
        }
        for (auto& c : active_counts) c.store(0, std::memory_order_relaxed);
    }

    size_t choose_replica(const std::vector<int32_t>& prompt_tokens) const {
        const size_t n = replicas.size();
        if (n <= 1) return 0;

        const size_t home = static_cast<size_t>(hash_prompt_prefix(prompt_tokens) % n);
        uint32_t min_load = std::numeric_limits<uint32_t>::max();
        size_t best_idx = home;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t load = active_counts[i].load(std::memory_order_relaxed);
            if (load < min_load) {
                min_load = load;
                best_idx = i;
            }
        }
        const uint32_t home_load = active_counts[home].load(std::memory_order_relaxed);
        if (home_load <= min_load + max_prefix_skew) {
            return home;
        }
        return best_idx;
    }

    void release_entry(const std::shared_ptr<InFlightEntry>& entry) {
        if (!entry) return;
        bool expected = false;
        if (!entry->released.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return;
        }
        active_counts[entry->replica_idx].fetch_sub(1, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lk(route_mu);
        auto it = in_flight.find(entry->request_id);
        if (it != in_flight.end() && it->second == entry) {
            in_flight.erase(it);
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
    if (!out || !factory || device_ids.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create_with_factory invalid arguments");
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
            cfg.dp_size = static_cast<uint32_t>(n);
            statuses[i] = factory(cfg, &replicas[i]);
        });
    }
    for (auto& t : workers) t.join();

    for (size_t i = 0; i < n; ++i) {
        if (!statuses[i].ok() || !replicas[i]) {
            for (auto& r : replicas) {
                if (r) r->stop();
            }
            return !statuses[i].ok() ? statuses[i]
                                     : Status::Err(ErrorCode::BackendError, "DpRouterEngine replica factory returned null");
        }
    }
    *out = std::make_unique<DpRouterEngine>(std::move(replicas), device_ids);
    return Status::Ok();
}

Status DpRouterEngine::create_from_replicas(std::vector<std::unique_ptr<Engine>> replicas,
                                            std::unique_ptr<DpRouterEngine>* out,
                                            std::vector<int32_t> device_ids,
                                            uint32_t max_prefix_skew) {
    if (!out || replicas.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create_from_replicas requires non-empty replicas");
    }
    for (const auto& r : replicas) {
        if (!r) {
            return Status::Err(ErrorCode::InvalidArgument, "DpRouterEngine::create_from_replicas null replica");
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
    // SplitMix64 finalizer
    h += 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

std::string DpRouterEngine::family() const {
    return impl_->replicas.empty() ? std::string() : impl_->replicas[0]->family();
}

Status DpRouterEngine::start() {
    const size_t n = impl_->replicas.size();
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
            return statuses[i];
        }
    }
    return Status::Ok();
}

void DpRouterEngine::stop() {
    const size_t n = impl_->replicas.size();
    std::vector<std::thread> workers;
    workers.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        workers.emplace_back([&, i]() {
            if (impl_->replicas[i]) impl_->replicas[i]->stop();
        });
    }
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

    const size_t idx = impl_->choose_replica(req.prompt_tokens);
    std::shared_ptr<InFlightEntry> entry;
    {
        std::lock_guard<std::mutex> lk(impl_->route_mu);
        if (synthetic) {
            do {
                req.request_id = impl_->synthetic_req_id.fetch_add(1, std::memory_order_relaxed);
                if (req.request_id == 0) {
                    req.request_id = impl_->synthetic_req_id.fetch_add(1, std::memory_order_relaxed);
                }
            } while (impl_->in_flight.find(req.request_id) != impl_->in_flight.end());
        } else if (impl_->in_flight.find(req.request_id) != impl_->in_flight.end()) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "DpRouterEngine::submit duplicate active request_id");
        }
        entry = std::make_shared<InFlightEntry>(idx, req.request_id, req.cancel_flag);
        impl_->in_flight.emplace(req.request_id, entry);
        impl_->active_counts[idx].fetch_add(1, std::memory_order_acq_rel);
    }

    Impl* impl_ptr = impl_.get();
    TokenCallback wrapped = [impl_ptr, entry, cb = std::move(on_event)](const TokenStreamEvent& ev) {
        if (cb) cb(ev);
        if (ev.finish_reason != FinishReason::None) {
            impl_ptr->release_entry(entry);
        }
    };

    Status st = impl_->replicas[idx]->submit(std::move(req), std::move(wrapped));
    if (!st.ok()) {
        impl_->release_entry(entry);
    }
    return st;
}

Status DpRouterEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                            uint32_t top_k,
                                            PromptLogprobsResult* out) {
    if (impl_->replicas.empty()) {
        return Status::Err(ErrorCode::BackendError, "DpRouterEngine has no replicas");
    }
    const size_t idx = impl_->choose_replica(prompt_tokens);
    return impl_->replicas[idx]->eval_prompt_logprobs(prompt_tokens, top_k, out);
}

Status DpRouterEngine::set_runtime_ab_flags(bool spec_enabled,
                                            bool head_screen_enabled,
                                            float cut_override) {
    for (auto& r : impl_->replicas) {
        Status st = r->set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

PrometheusSnapshot DpRouterEngine::metrics_snapshot() const {
    PrometheusSnapshot agg;
    if (impl_->replicas.empty()) return agg;

    agg = impl_->replicas[0]->metrics_snapshot();
    for (size_t i = 1; i < impl_->replicas.size(); ++i) {
        const PrometheusSnapshot s = impl_->replicas[i]->metrics_snapshot();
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
        agg.ssd_cache_read_secs_tot  += s.ssd_cache_read_secs_tot;
        agg.kv_pages_used            += s.kv_pages_used;
        agg.kv_pages_total           += s.kv_pages_total;
        agg.gpu_step_seconds_sum     += s.gpu_step_seconds_sum;
        agg.gpu_step_count           += s.gpu_step_count;
        if (s.ple_gather_seconds >= 0.0) {
            agg.ple_gather_seconds = (agg.ple_gather_seconds < 0.0) ? s.ple_gather_seconds
                                                                    : (agg.ple_gather_seconds + s.ple_gather_seconds);
        }
    }
    ExtraMetric dp_m;
    dp_m.name    = "dp_size";
    dp_m.type    = "gauge";
    dp_m.help    = "Number of data-parallel engine replicas.";
    dp_m.is_int  = true;
    dp_m.int_val = impl_->replicas.size();
    agg.extra_metrics.push_back(std::move(dp_m));
    return agg;
}

std::vector<SlotStatus> DpRouterEngine::slots_status() const {
    std::vector<SlotStatus> out;
    for (size_t i = 0; i < impl_->replicas.size(); ++i) {
        auto s = impl_->replicas[i]->slots_status();
        for (auto& slot : s) {
            slot.id += static_cast<uint32_t>(i) * kSlotReplicaStride;
            out.push_back(slot);
        }
    }
    return out;
}

ServerInfo DpRouterEngine::server_info() const {
    ServerInfo info;
    if (impl_->replicas.empty()) return info;
    info = impl_->replicas[0]->server_info();
    info.dp_size = static_cast<uint32_t>(impl_->replicas.size());
    info.max_num_seqs = 0;
    for (const auto& r : impl_->replicas) {
        info.max_num_seqs += r->server_info().max_num_seqs;
    }
    return info;
}

bool DpRouterEngine::cancel(uint64_t request_id) {
    std::shared_ptr<InFlightEntry> entry;
    {
        std::lock_guard<std::mutex> lk(impl_->route_mu);
        auto it = impl_->in_flight.find(request_id);
        if (it == impl_->in_flight.end()) return false;
        entry = it->second;
    }
    if (entry && entry->cancel_flag) {
        entry->cancel_flag->store(true, std::memory_order_release);
    }
    return true;
}

std::optional<size_t> DpRouterEngine::replica_for_request(uint64_t request_id) const {
    std::lock_guard<std::mutex> lk(impl_->route_mu);
    auto it = impl_->in_flight.find(request_id);
    if (it == impl_->in_flight.end()) return std::nullopt;
    return it->second->replica_idx;
}

DpHealthSnapshot DpRouterEngine::health() const {
    DpHealthSnapshot h;
    h.ready = is_ready();
    h.dp_size = impl_->replicas.size();
    h.active_requests = total_active_requests();
    for (const auto& r : impl_->replicas) {
        h.waiting_requests += r->metrics_snapshot().requests_waiting;
    }
    return h;
}

size_t DpRouterEngine::dp_size() const noexcept { return impl_->replicas.size(); }
const std::vector<int32_t>& DpRouterEngine::device_ids() const noexcept { return impl_->device_ids; }

uint32_t DpRouterEngine::active_requests(size_t replica_idx) const noexcept {
    if (replica_idx >= impl_->active_counts.size()) return 0;
    return impl_->active_counts[replica_idx].load(std::memory_order_relaxed);
}

uint64_t DpRouterEngine::total_active_requests() const noexcept {
    uint64_t total = 0;
    for (const auto& c : impl_->active_counts) {
        total += c.load(std::memory_order_relaxed);
    }
    return total;
}

} // namespace armature
