# `armature` — Architecture & Zero-Regression Migration Plan

**Date:** 2026-12-19  
**Status:** Accepted design (ready for `/opt/code/armature` repo initialization)  
**Naming:** Repo `/opt/code/armature` · Prose `Armature` · C++ namespace `armature` · CMake prefix `armature_` · Header root `include/armature/`  
**Consumers:** [`magneto`](file:///opt/code/magneto) (AMD R9700 / HIP), [`dynamo`](file:///opt/code/dynamo) (Apple M5 Max / Metal 4), [`stator`](file:///opt/code/stator) (NVIDIA GB10 / CUDA + RoCEv2), and future third-party GPU backends.

---

## 1. Purpose & Boundary

**Armature** is the shared, pure-C++20 CPU serving runtime and contract layer that all native GPU engines mount onto. Each GPU engine stays an independent repo with its own hardware-optimal quantizations, roofline kernels, physical KV/VRAM management, graph capture, and interconnects; Armature eliminates the ~30K LOC of duplicated CPU frontend/tokenizer/parser/scheduler/cache/server code and prevents feature & API drift.

```mermaid
flowchart TD
    SPEC["engine-spec (YAML parity, math contracts, Python KL21/T=0/API harness)"]
    ARM["armature (pure C++20 static libs, zero GPU headers, zero homelab coupling)"]
    MAG["magneto (ROCm/HIP · RDNA4 · discrete VRAM)"]
    DYN["dynamo (Metal 4 NAX · M5 Max · unified RAM)"]
    STA["stator (CUDA/PTX · SM121 · RoCEv2 TP=2)"]
    EXT["Future / 3rd-Party GPU Engines (Vulkan, Xe/SYCL, MI300X, B200, ...)"]

    ARM --> MAG
    ARM --> DYN
    ARM --> STA
    ARM --> EXT
    SPEC -. verifies .-> MAG
    SPEC -. verifies .-> DYN
    SPEC -. verifies .-> STA
    SPEC -. verifies .-> EXT
```

### Delivery Mechanism
- Consumed by `magneto`, `dynamo`, and `stator` as a **pinned git submodule at `third_party/armature/`** (or `add_subdirectory()`).
- Why submodule over remote `FetchContent`: `scripts/tatooine_sync_build.sh` and `scripts/spark_sync_build.sh` `rsync` the checkout directly to remote/Docker builders with zero network fetch, and each engine advances its pinned `armature` SHA only after passing its own `fleetq`-guarded gates.

---

## 2. Day-1 Extensibility Invariants (For External GPU Engines)

These five constraints are non-negotiable from commit 1 so external contributors can build a new GPU backend against `armature` without patching `armature`:

1. **String-Keyed Registries (No Closed Model/Tokenizer Enums):**
   - Replace hardcoded `enum class ModelFamily` and `enum class TokenizerKind` in public headers with string IDs (`"qwen4"`, `"inkling2"`, `"muse_glimmer"`, `"nemochonk"`, `"deepseek_v41"`, etc.) plus runtime registration hooks (`ModelRegistry`, `TokenizerRegistry`, `ChatTemplateRegistry`, `StreamParserRegistry`).
   - External engines can reuse any built-in model frontend **or** register new models/tokenizers/templates with zero changes to `armature`.
2. **Zero Physical GPU Memory or Topology Assumptions:**
   - `armature` speaks strictly in **logical** token IDs, logical page/block IDs (`RadixTree`, `Scheduler`), and opaque byte spans (`SsdStore` snapshots).
   - Never include GPU headers or expose `dev_ptr`, `MTLBuffer`, `cudaStream_t`, unified-vs-discrete assumptions, or KV tensor layouts. Physical `kv_pool`, `state_pool`, and `ring_snapshot` stay owned by each GPU engine.
3. **Parameterized Telemetry & Server Metadata (Zero Struct Drift):**
   - `PrometheusSnapshot` takes a `metric_prefix` (`"magneto"`, `"dynamo"`, `"stator"`, or any third-party engine name) plus `std::vector<ExtraMetric>` for backend-only gauges/counters (`hip_graph_hits`, `ple_gather_seconds`, `vram_used_bytes`, `ep_size`, etc.).
   - `ServerInfo` carries canonical shared fields (`model_id`, `model_family`, `owned_by`, `max_model_len`, `spec_mode`, `tp_size`, `dp_size`, `ep_size`, etc.) plus `std::vector<ExtraField>` for backend-specific metadata (`device_name`, `gcn_arch`, `cuda_graphs_on`, etc.).
   - Contract preserved: when `spec_enabled == false`, `GET /metrics` **must omit** all `vllm:spec_decode_*` lines (`localeval` compatibility).
4. **Ship a ~300-LOC `armature-reference` Starter Backend:**
   - Include a minimal pure-CPU `ReferenceEngine : public armature::Engine` + copyable `examples/starter_engine/CMakeLists.txt` that compiles in seconds and passes 100% of the OpenAI/SSE/Prometheus/grammar/`engine-spec` contract suite.
5. **Zero Homelab Coupling & Portable Dependencies:**
   - No `fleetq`, `unanimis`, or host-specific paths (`endor`, `tatooine`, `spark1`/`spark2`) anywhere in `armature`.
   - Third-party C++ dependencies strictly limited to **`simdjson`**, **`llhttp`**, and **`fmt`** (already used by all three engines), resolved via `find_package` / Homebrew / pkg-config with a clean `FetchContent` fallback.
   - Isolate OS-specific calls behind two small (~120–150 LOC) internal platform shims (`src/platform/`):
     - `reactor_kqueue.cpp` (macOS) / `reactor_epoll.cpp` (Linux) — extensible to Windows IOCP later.
     - `direct_io_apple.cpp` (`F_NOCACHE`) / `direct_io_linux.cpp` (`O_DIRECT` + `posix_fadvise`).

---

## 3. Repository Layout & CMake Targets (`/opt/code/armature`)

```text
/opt/code/armature/
├── AGENTS.md
├── CMakeLists.txt
├── LICENSE
├── README.md
├── STATE.md
├── cmake/
│   ├── ArmatureDeps.cmake          # simdjson, llhttp, fmt (system/brew -> FetchContent fallback)
│   └── ArmatureCompileOpts.cmake   # C++20, -Wall -Wextra -Werror, zero GPU flags
├── docs/
│   └── plans/
│       └── 2026-12-19-armature-architecture.md
├── include/armature/               # Pure C++20 public headers (zero third-party or OS leakage)
│   ├── types.hpp                   # Status, ErrorCode, SamplingParams, FinishReason, RequestMetrics
│   ├── engine.hpp                  # GenerationRequest, TokenStreamEvent, PromptLogprobsResult,
│   │                               # PrometheusSnapshot, ServerInfo, SlotStatus, Engine
│   ├── registry.hpp                # String-keyed ModelBackend / Tokenizer / Template / Parser registries
│   ├── tokenizer.hpp               # Tokenizer, ChatTemplateRenderer, StreamDeltaParser, JsonSchemaGrammar
│   ├── cache.hpp                   # RadixTree, Scheduler, SuffixAutomaton, AdaptiveSpecState, SsdStore, Blake3
│   ├── dp_router.hpp               # Multi-replica DpRouterEngine : public Engine (reusable DP=N)
│   ├── server.hpp                  # HttpServerConfig, OpenAiServer facade
│   └── format.hpp                  # (Phase 4) Frozen DYNAMO01/STATOR01 headers, FITQ/safetensors metadata
├── src/
│   ├── platform/                   # Tiny OS shims (kqueue vs epoll+eventfd; F_NOCACHE vs O_DIRECT)
│   ├── tokenizer/                  # armature_tokenizer (deps: simdjson)
│   │   ├── bpe_core.{hpp,cpp}, unicode_tables.hpp, text_util.cpp, json_grammar.cpp
│   │   ├── loaders/                # tiktoken, hf_bpe, deepseek_v41, muse_glimmer, nemochonk
│   │   ├── pretok/                 # o200k, qwen4, deepseek_v41
│   │   ├── templates/              # inkling2, qwen4, deepseek_v41, muse_glimmer, nemochonk
│   │   └── parsers/                # inkling2, qwen4, deepseek_v41, muse_glimmer, nemochonk, factory
│   ├── cache/                      # armature_cache (deps: platform)
│   │   ├── blake3.hpp, radix_tree.cpp, scheduler.{hpp,cpp}
│   │   ├── suffix_automaton.{hpp,cpp}, adaptive_spec.cpp, ssd_store.cpp
│   ├── runtime/                    # armature_runtime (deps: tokenizer, cache)
│   │   ├── registry.cpp, dp_router_engine.cpp
│   ├── server/                     # armature_server (deps: tokenizer, platform, llhttp, fmt, simdjson)
│   │   ├── http_server.cpp, openai_api.cpp, metrics.cpp, server_internal.hpp
│   └── format/                     # (Phase 4) bundle_header.cpp, json_meta.cpp, fitq_meta.cpp, safetensors_meta.cpp
├── examples/
│   └── starter_engine/             # ~300-LOC ReferenceEngine + standalone CMakeLists.txt
└── tests/
    ├── unit/                       # Tokenizer, template, parser, grammar, radix, scheduler, ssd, server
    └── property/                   # Deterministic-seed property tests for every module & bug fix
```

### Target Dependency Graph (Zero Circularity)
- `armature_headers` (INTERFACE)
- `armature_platform` (STATIC)
- `armature_tokenizer` (STATIC → `simdjson`)
- `armature_cache` (STATIC → `armature_platform`)
- `armature_runtime` (STATIC → `armature_tokenizer`, `armature_cache`)
- `armature_server` (STATIC → `armature_tokenizer`, `armature_platform`, `llhttp`, `fmt`, `simdjson`)
- `armature_format` (STATIC → `simdjson`, Phase 4)
- Umbrella target: `armature::core` (links all of the above cleanly)

---

## 4. Exact Source Mapping & Reconciliation Notes

| Armature Component | Primary Seed | Folded Additions / Fixes |
| :--- | :--- | :--- |
| `tokenizer/` core + `inkling2`, `qwen4`, `deepseek_v41`, `muse_glimmer` | `stator/src/tokenizer/` | Keep `magneto`'s `tool_call_index` and options-aware `make_stream_parser_for(opts)` on `StreamDeltaParser` / `ChatTemplateRenderer`; **fix `muse_glimmer_template.cpp` ignoring `enable_thinking=false`** once for all engines. |
| `tokenizer/` `nemochonk` | `magneto/models/nemochonk/src/nemochonk_{tokenizer,chat}.cpp` | Port into `armature/src/tokenizer/{loaders,templates,parsers}/` so Dynamo & Stator get NemoChonk frontend parity immediately. |
| `cache/` (`radix_tree`, `scheduler`, `suffix_automaton`, `blake3`, `ssd_store`) | `stator/src/cache/` | Add `dynamo/src/cache/ssd_store.cpp` macOS `F_NOCACHE` path into `src/platform/direct_io_apple.cpp`; keep `SuffixAutomaton::last_match_len()` from `dynamo`; merge `magneto/core/runtime/adaptive_spec.cpp` improvements. |
| `runtime/dp_router_engine.cpp` | `magneto/core/runtime/dp_router_engine.{hpp,cpp}` | Generalize over `std::vector<std::unique_ptr<armature::Engine>>` so any multi-GPU engine (`magneto` 2× R9700, `stator` 2× GB10) gets `DP=N` for free. |
| `server/` (`http_server`, `openai_api`, `metrics`) | `stator/src/server/` | Fold in `dynamo/src/server/http_server.cpp` macOS `kqueue` backend (`src/platform/reactor_kqueue.cpp`), `magneto`'s `tool_call_index` SSE emission, and `metric_prefix` + `ExtraMetric`/`ExtraField` parameterization. |
| `format/` (Phase 4) | `stator/src/format/` + `dynamo/src/format/fitq_container.*` + `magneto/core/runtime/formats/safetensors.cpp` | Keep `static_assert(sizeof)` / `static_assert(offsetof)` byte-exact proofs for `DYNAMO01` v1/v2 and `STATOR01`. |

---

## 5. Phased Execution & Verification Gates

### Phase 0 — Build & Verify `armature` Standalone (macOS + Linux CPU)
- Scaffold `/opt/code/armature` with `CMakeLists.txt`, `AGENTS.md`, `STATE.md`, and layers 1–3 (`platform`, `tokenizer`, `cache`, `runtime`, `server`) + `examples/starter_engine/`.
- **Gate:**
  - `0` warnings under `-Wall -Wextra -Werror` on **both** macOS Clang (`endor`) and Linux GCC/Clang (`spark1` or `tatooine` CPU container).
  - Full CPU unit + property `ctest` suite PASS (covering all 5 model tokenizers/templates/parsers, `json_grammar`, `radix_tree`, `scheduler`, `suffix_automaton`, `ssd_store`, `dp_router`, `openai_api`, and `/metrics` `vllm:spec_decode_*` omission contract).
  - `armature-reference` starter server passes end-to-end HTTP/SSE contract tests.

### Phase 1 — Adopt in `stator` (Lowest Delta)
- Work in `/opt/code/stator/.worktrees/armature-adopt`.
- Add submodule `third_party/armature`; add thin `using armature::...;` compatibility aliases in `include/stator/*.hpp` so `src/models/` needs minimal churn.
- Remove duplicated CPU `.cpp` files from `stator/src/{tokenizer,server}` and `stator/src/cache/{radix_tree,scheduler,suffix_automaton,ssd_store,blake3}`.
- **Gate (`fleetq`):** `scripts/spark_sync_build.sh` (`-DSTATOR_WERROR=ON`, `0` warnings), 100% `ctest` PASS, live `/v1/models` + `/v1/chat/completions` + `/metrics` contract PASS, zero speed/parity regression.

### Phase 2 — Adopt in `dynamo` (Proves macOS `kqueue` + `F_NOCACHE` + Obj-C++)
- Work in `/opt/code/dynamo/.worktrees/armature-adopt`.
- Add submodule `third_party/armature`; wire `armature::core` into `CMakeLists.txt`; remove duplicated CPU files.
- **Gate (`fleetq`):** `Release -DDYNAMO_WERROR=ON` (`0` warnings), full `ctest`, **0-bit diff** `dynamo-bench golden-dump` on `inkling2` and `qwen4`, live HTTP/Prometheus contract PASS.

### Phase 3 — Adopt in `magneto` (Eliminates Existing Drift)
- Work in `/opt/code/magneto/.worktrees/armature-adopt`.
- Add submodule `third_party/armature`; replace `core/tokenizer/`, `core/server/`, `core/cache/{radix_tree,ssd_store,blake3}`, `core/runtime/{scheduler,suffix_automaton,adaptive_spec,dp_router_engine}`, and `models/{nemochonk,qwen4}/src/*_{tokenizer,chat}.cpp`.
- **Gate (`fleetq`):** `scripts/tatooine_sync_build.sh` (`ctest -L cpu`, `0` warnings), then GPU gate (`ctest -L gpu`, 100% `PRIV=0, VSP=0, SSP=0`, `T=0` parity, HTTP contract PASS).

### Phase 4 — Shared Format Metadata & `engine-spec` Integration
- Optionally lift frozen header/metadata parsers (`DYNAMO01` / `STATOR01` / `FITQ` / `safetensors`) into `armature_format`.
- Stand up `/opt/code/engine-spec` with `engine-parity.yaml` (tracking each engine's pinned `armature` SHA + model/API matrix), consolidated per-model math contracts, and shared Python `KL21` / golden / `T=0` parity test runners.
