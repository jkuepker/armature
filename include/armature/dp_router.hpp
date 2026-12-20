#pragma once

// include/armature/dp_router.hpp — Generic multi-replica Data-Parallel (`DP=N`) Engine router.
// Load-aware, prefix-sticky request routing over N independent `armature::Engine` instances.
//
// Routing policy (all decisions are taken while holding the router lock, so concurrent submits can
// never pile onto one replica between "choose" and "account"):
//   1. Prefer non-saturated replicas (`active < server_info().max_num_seqs`).
//   2. Minimize `active_requests * kSlotLoadWeightTokens + queued_prefill_tokens`.
//   3. Prefix affinity: a warm prefix (recently routed to its hash-home replica) stays on its home
//      replica unless that replica is saturated / backed up beyond `max_prefix_skew`.
//   4. Complete ties favor the hash-home replica; eval_prompt_logprobs ties rotate round-robin.
//
// The router never touches GPU state: replicas are opaque `armature::Engine` objects.

#include "armature/engine.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace armature {

struct DpHealthSnapshot {
    bool     ready            = false;
    size_t   dp_size          = 0;
    uint64_t active_requests  = 0;
    uint64_t waiting_requests = 0;
};

class DpRouterEngine final : public Engine {
public:
    static constexpr uint32_t kSlotReplicaStride    = 1000u;
    static constexpr size_t   kDefaultPrefixTokens  = 256u;
    static constexpr uint64_t kSlotLoadWeightTokens = 2048u;

    using ReplicaFactory = std::function<Status(const EngineConfig&, std::unique_ptr<Engine>*)>;

    explicit DpRouterEngine(std::vector<std::unique_ptr<Engine>> replicas,
                            std::vector<int32_t> device_ids = {},
                            uint32_t max_prefix_skew = 0u);
    ~DpRouterEngine() override;

    DpRouterEngine(const DpRouterEngine&) = delete;
    DpRouterEngine& operator=(const DpRouterEngine&) = delete;

    // Parallel replica construction (one thread per device). Validates device ids (non-negative,
    // unique), rejects dp>1 x tp>1, and for dp>1 splits `ram_cache_max_bytes` / `ssd_cache_max_bytes`
    // evenly and gives each replica its own `<ssd_cache_dir>/dp<i>` sub-directory. Failed replicas
    // are torn down before the error is returned.
    static Status create_with_factory(const EngineConfig& base_cfg,
                                      const std::vector<int32_t>& device_ids,
                                      ReplicaFactory factory,
                                      std::unique_ptr<DpRouterEngine>* out);

    // Same as above, but yields the type-erased `Engine` interface.
    static Status create_with_factory(const EngineConfig& base_cfg,
                                      const std::vector<int32_t>& device_ids,
                                      ReplicaFactory factory,
                                      std::unique_ptr<Engine>* out);

    static Status create_from_replicas(std::vector<std::unique_ptr<Engine>> replicas,
                                       std::unique_ptr<DpRouterEngine>* out,
                                       std::vector<int32_t> device_ids = {},
                                       uint32_t max_prefix_skew = 0u);

    // Deterministic 64-bit FNV-1a + SplitMix64 hash over first min(len, max_prefix_tokens) tokens.
    static uint64_t hash_prompt_prefix(const std::vector<int32_t>& prompt_tokens,
                                       size_t max_prefix_tokens = kDefaultPrefixTokens) noexcept;

    std::string family() const override;
    Status      start() override;
    void        stop() override; // idempotent (the destructor calls it too)
    bool        is_ready() const noexcept override;

    Status submit(GenerationRequest req, TokenCallback on_event) override;

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override;

    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override;

    // Counters are summed across replicas; `extra_metrics` are merged by (name, labels): counters and
    // `*_bytes` gauges are summed, other gauges keep the first replica's value. A `dp_size` gauge is
    // appended.
    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    bool                        cancel(uint64_t request_id);
    std::optional<size_t>       replica_for_request(uint64_t request_id) const;
    DpHealthSnapshot            health() const;
    uint32_t                    max_model_len() const;
    size_t                      dp_size() const noexcept;
    const std::vector<int32_t>& device_ids() const noexcept;
    uint32_t                    active_requests(size_t replica_idx) const noexcept;
    uint64_t                    total_active_requests() const noexcept;
    uint64_t                    routed_count(size_t replica_idx) const noexcept;
    ServerInfo                  replica_server_info(size_t replica_idx) const;
    PrometheusSnapshot          replica_metrics_snapshot(size_t replica_idx) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Free helper: build a DP router over `device_ids.size()` replicas produced by `factory`.
Status create_dp_engine(const EngineConfig& base_cfg,
                        const std::vector<int32_t>& device_ids,
                        DpRouterEngine::ReplicaFactory factory,
                        std::unique_ptr<Engine>* out);

} // namespace armature
