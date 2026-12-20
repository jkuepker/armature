// src/server/metrics.cpp — Parameterized Prometheus `/metrics` serializer (`localeval`-compliant).
//
// Emits vLLM-compatible gauges & counters (`vllm:*`), conditional `vllm:spec_decode_*`
// (OMITTED completely when `snap.spec_enabled == false`), plus `<metric_prefix>_*` and
// backend-defined `extra_metrics`.

#include "armature/server.hpp"

#include <fmt/format.h>

#include <cmath>
#include <string>
#include <string_view>

namespace armature {
namespace {

double safe_finite(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

std::string sanitize_ident(std::string_view raw, std::string_view fallback) {
    if (raw.empty()) return std::string(fallback);
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == ':';
        out.push_back(ok ? c : '_');
    }
    return out;
}

void append_u64_metric(std::string* out,
                       std::string_view name,
                       std::string_view type,
                       std::string_view help,
                       uint64_t value,
                       std::string_view labels = {}) {
    if (labels.empty()) {
        fmt::format_to(std::back_inserter(*out),
                       "# HELP {} {}\n"
                       "# TYPE {} {}\n"
                       "{} {}\n",
                       name, help, name, type, name, value);
    } else {
        fmt::format_to(std::back_inserter(*out),
                       "# HELP {} {}\n"
                       "# TYPE {} {}\n"
                       "{}{{{}}} {}\n",
                       name, help, name, type, name, labels, value);
    }
}

void append_f64_metric(std::string* out,
                       std::string_view name,
                       std::string_view type,
                       std::string_view help,
                       double value,
                       std::string_view labels = {}) {
    if (labels.empty()) {
        fmt::format_to(std::back_inserter(*out),
                       "# HELP {} {}\n"
                       "# TYPE {} {}\n"
                       "{} {:.6f}\n",
                       name, help, name, type, name, safe_finite(value));
    } else {
        fmt::format_to(std::back_inserter(*out),
                       "# HELP {} {}\n"
                       "# TYPE {} {}\n"
                       "{}{{{}}} {:.6f}\n",
                       name, help, name, type, name, labels, safe_finite(value));
    }
}

} // namespace

std::string format_prometheus_metrics(const PrometheusSnapshot& snap) {
    const std::string pfx = sanitize_ident(snap.metric_prefix, "armature");
    std::string out;
    out.reserve(2560);

    // Always-present vLLM-compatible gauges & counters.
    append_u64_metric(&out, "vllm:num_requests_running", "gauge",
                      "Number of requests currently running on GPU.",
                      snap.requests_running);
    append_u64_metric(&out, "vllm:num_requests_waiting", "gauge",
                      "Number of requests waiting to be processed.",
                      snap.requests_waiting);
    append_u64_metric(&out, "vllm:prompt_tokens_total", "counter",
                      "Number of prefill tokens processed.",
                      snap.prompt_tokens_total);
    append_u64_metric(&out, "vllm:generation_tokens_total", "counter",
                      "Number of generation tokens processed.",
                      snap.generation_tokens_total);
    append_u64_metric(&out, "vllm:prefix_cache_hits_total", "counter",
                      "Prefix cache hits, in terms of number of cached tokens.",
                      snap.prefix_cache_hits_total);
    append_u64_metric(&out, "vllm:prefix_cache_queries_total", "counter",
                      "Prefix cache queries, in terms of number of queried tokens.",
                      snap.prefix_cache_queries_tot);

    // Conditional speculative decoding counters: emitted ONLY when spec_enabled == true!
    if (snap.spec_enabled) {
        append_u64_metric(&out, "vllm:spec_decode_num_draft_tokens_total", "counter",
                          "Number of speculative draft tokens proposed.",
                          snap.spec_draft_tokens_total);
        append_u64_metric(&out, "vllm:spec_decode_num_accepted_tokens_total", "counter",
                          "Number of speculative draft tokens accepted.",
                          snap.spec_accepted_total);
        append_u64_metric(&out, "vllm:spec_decode_num_drafts_total", "counter",
                          "Number of speculative verification passes executed.",
                          snap.spec_drafts_total);
    }

    // Engine-prefixed shared telemetry (`<metric_prefix>_*`).
    append_u64_metric(&out, pfx + "_suffix_draft_tokens_total", "counter",
                      "Stage-0 Suffix Automaton proposed tokens.",
                      snap.suffix_draft_tokens_tot);
    append_u64_metric(&out, pfx + "_suffix_accepted_tokens_total", "counter",
                      "Stage-0 Suffix Automaton accepted tokens.",
                      snap.suffix_accepted_tot);
    append_u64_metric(&out, pfx + "_ssd_cache_hits_total", "counter",
                      "Number of NVMe SSD prefix cache hits.",
                      snap.ssd_cache_hits_total);
    append_u64_metric(&out, pfx + "_ssd_cache_read_bytes_total", "counter",
                      "Total bytes read from NVMe SSD prefix cache.",
                      snap.ssd_cache_read_bytes_tot);
    append_f64_metric(&out, pfx + "_ssd_cache_read_seconds_total", "counter",
                      "Cumulative seconds spent reading from NVMe SSD prefix cache.",
                      snap.ssd_cache_read_secs_tot);
    append_u64_metric(&out, pfx + "_kv_blocks_used", "gauge",
                      "Currently allocated paged full-attention KV blocks.",
                      snap.kv_pages_used);
    append_u64_metric(&out, pfx + "_kv_blocks_total", "gauge",
                      "Total paged full-attention KV blocks in pool.",
                      snap.kv_pages_total);
    append_f64_metric(&out, pfx + "_gpu_step_seconds", "counter",
                      "Cumulative GPU execution step seconds.",
                      snap.gpu_step_seconds_sum);
    append_u64_metric(&out, pfx + "_gpu_step_count_total", "counter",
                      "Total GPU execution steps completed.",
                      snap.gpu_step_count);
    if (snap.ple_gather_seconds >= 0.0) {
        append_f64_metric(&out, pfx + "_ple_gather_seconds", "counter",
                          "Total seconds spent gathering unwired embedding rows on CPU.",
                          snap.ple_gather_seconds);
    }

    // Backend-defined extra telemetry.
    for (const ExtraMetric& m : snap.extra_metrics) {
        if (m.name.empty()) continue;
        const std::string full_name =
            (m.name.find(':') != std::string::npos) ? sanitize_ident(m.name, "extra")
                                                    : (pfx + "_" + sanitize_ident(m.name, "extra"));
        const std::string_view mtype = m.type.empty() ? std::string_view("gauge") : std::string_view(m.type);
        const std::string_view help = m.help.empty() ? std::string_view("Backend telemetry metric.") : std::string_view(m.help);
        if (m.is_int) {
            append_u64_metric(&out, full_name, mtype, help, m.int_val, m.labels);
        } else {
            append_f64_metric(&out, full_name, mtype, help, m.value, m.labels);
        }
    }

    return out;
}

std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version) {
    const std::string pfx = sanitize_ident(snap.metric_prefix, "armature");
    std::string out = format_prometheus_metrics(snap);
    std::string family(model_family.empty() ? std::string_view("unknown") : model_family);
    for (char& c : family) {
        if (c == '"' || c == '\\' || c == '\n') c = '_';
    }
    fmt::format_to(std::back_inserter(out),
                   "# HELP {}_model_info Served model family and bundle format version.\n"
                   "# TYPE {}_model_info gauge\n"
                   "{}_model_info{{family=\"{}\",format=\"v{}\"}} 1\n",
                   pfx, pfx, pfx, family, bundle_format_version);
    return out;
}

} // namespace armature
