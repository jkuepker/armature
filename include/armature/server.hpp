#pragma once

// include/armature/server.hpp — Public OpenAI HTTP/1.1 + SSE + Prometheus server facade.

#include "armature/engine.hpp"
#include "armature/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace armature {

struct ServerLaunchMeta {
    std::string quant          = "unknown";
    std::string spec_cut       = "adaptive";
    std::string ssd_cache_dir;
    std::string drafter_model;
    uint32_t    drafter_k      = 0;
    std::string drafter_prec;
    std::string toolchain;
    std::string build_info     = "armature v0.1 C++20";
    std::string model_family;
    uint32_t    bundle_format_version = 0;
    std::vector<ExtraField> extra_fields;
};

struct HttpServerConfig {
    std::string host            = "127.0.0.1";
    uint16_t    port            = 8080; // 0 = ephemeral OS-assigned port
    uint32_t    max_connections = 256;
    uint32_t    keepalive_sec   = 60;
    size_t      max_body_bytes  = 64u * 1024u * 1024u;
};

using StreamParserFactory = std::function<std::unique_ptr<StreamDeltaParser>(bool starts_in_reasoning)>;

// Formats a PrometheusSnapshot to Prometheus text exposition format (v0.0.4).
std::string format_prometheus_metrics(const PrometheusSnapshot& snap);
std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version);

// Complete OpenAI-compatible HTTP/1.1 + SSE server mounted on any `armature::Engine`.
class OpenAiServer {
public:
    OpenAiServer(HttpServerConfig http_cfg,
                 Engine* engine,
                 const Tokenizer* tokenizer,
                 const ChatTemplateRenderer* chat_template,
                 ServerLaunchMeta launch_meta = {},
                 StreamParserFactory parser_factory = {});
    ~OpenAiServer();

    OpenAiServer(const OpenAiServer&) = delete;
    OpenAiServer& operator=(const OpenAiServer&) = delete;

    Status   start();
    void     stop();
    uint16_t bound_port() const noexcept;
    bool     is_running() const noexcept;
    uint32_t active_connections() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace armature
