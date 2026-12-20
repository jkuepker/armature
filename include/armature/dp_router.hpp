#pragma once

// include/armature/dp_router.hpp — Generic multi-replica Data-Parallel (`DP=N`) Engine router.
// Prefix-sticky + least-loaded request routing over N independent `armature::Engine` instances.

#include "armature/engine.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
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
    static constexpr uint32_t kSlotReplicaStride   = 1000u;
    static constexpr size_t   kDefaultPrefixTokens = 256u;

    using ReplicaFactory = std::function<Status(const EngineConfig&, std::unique_ptr<Engine>*)>;

    explicit DpRouterEngine(std::vector<std::unique_ptr<Engine>> replicas,
                            std::vector<int32_t> device_ids = {},
                            uint32_t max_prefix_skew = 0u);
    ~DpRouterEngine() override;

    DpRouterEngine(const DpRouterEngine&) = delete;
    DpRouterEngine& operator=(const DpRouterEngine&) = delete;

    static Status create_with_factory(const EngineConfig& base_cfg,
                                      const std::vector<int32_t>& device_ids,
                                      ReplicaFactory factory,
                                      std::unique_ptr<DpRouterEngine>* out);

    static Status create_from_replicas(std::vector<std::unique_ptr<Engine>> replicas,
                                       std::unique_ptr<DpRouterEngine>* out,
                                       std::vector<int32_t> device_ids = {},
                                       uint32_t max_prefix_skew = 0u);

    // Deterministic 64-bit FNV-1a + SplitMix64 hash over first min(len, max_prefix_tokens) tokens.
    static uint64_t hash_prompt_prefix(const std::vector<int32_t>& prompt_tokens,
                                       size_t max_prefix_tokens = kDefaultPrefixTokens) noexcept;

    std::string family() const override;
    Status      start() override;
    void        stop() override;
    bool        is_ready() const noexcept override;

    Status submit(GenerationRequest req, TokenCallback on_event) override;

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override;

    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override;

    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    bool                        cancel(uint64_t request_id);
    std::optional<size_t>       replica_for_request(uint64_t request_id) const;
    DpHealthSnapshot            health() const;
    size_t                      dp_size() const noexcept;
    const std::vector<int32_t>& device_ids() const noexcept;
    uint32_t                    active_requests(size_t replica_idx) const noexcept;
    uint64_t                    total_active_requests() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace armature
