# AGENTS.md — `armature`

Standing instructions for `/opt/code/armature`: the shared, pure-C++20 CPU serving runtime and contract library for native GPU inference engines (`magneto`, `dynamo`, `stator`, and external third-party backends).

Authoritative blueprint: [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md). Live status: [STATE.md](STATE.md).

---

## 1. Non-Negotiable Core Invariants

1. **Zero GPU headers & zero physical memory assumptions:**
   - Pure portable C++20 only. **Never** include CUDA, HIP, Metal, Vulkan, SYCL, or Objective-C++ headers anywhere in `armature`.
   - `armature` speaks strictly in logical token IDs, logical page IDs (`RadixTree`, `Scheduler`), and opaque byte spans (`SsdStore`). Physical `kv_pool`, `state_pool`, and device buffers stay in each GPU engine.
2. **String-keyed registries (no closed model/tokenizer enums):**
   - Model families, tokenizers, chat templates, and stream parsers are registered by string ID (`"qwen4"`, `"inkling2"`, `"muse_glimmer"`, `"nemochonk"`, `"deepseek_v41"`, etc.) so external GPU engines can add models without patching `armature`.
3. **Zero homelab coupling:**
   - No `fleetq`, `unanimis`, or host-specific paths (`endor`, `tatooine`, `spark1`/`spark2`) anywhere in `armature`.
   - Only three third-party C++ dependencies: **`simdjson`**, **`llhttp`**, and **`fmt`** (system/Homebrew discovery with `FetchContent` fallback).
4. **Zero-warning build gate:**
   - `-Wall -Wextra -Wno-unused-parameter -Werror` (`ARMATURE_WERROR=ON`) on both macOS Clang and Linux GCC/Clang.
   - Standard build & test:
     `cmake -B build -DCMAKE_BUILD_TYPE=Release -DARMATURE_WERROR=ON && cmake --build build -j && (cd build && ctest --output-on-failure)`
5. **Parameterized telemetry & OpenAI/Prometheus contract:**
   - `PrometheusSnapshot` emits `vllm:*` gauges/counters plus `<metric_prefix>_*` and `extra_metrics`.
   - **CRITICAL:** When `spec_enabled == false`, `GET /metrics` **MUST OMIT** all `vllm:spec_decode_*` lines (`localeval` compatibility).
6. **Property-test mandate:**
   - Every bug discovered and fixed MUST be accompanied by a deterministic-seed randomized property test under `tests/property/` before merge.

---

## 2. Module Layout & Dependency Direction

| Target | Path | Dependencies |
| :--- | :--- | :--- |
| `armature_headers` | `include/armature/*.hpp` | None (pure C++20 standard library only) |
| `armature_platform` | `src/platform/` | `armature_headers` (tiny OS shims: `F_NOCACHE`/`O_DIRECT`, socket flags) |
| `armature_tokenizer` | `src/tokenizer/` | `armature_headers`, `armature::SIMDJSON` |
| `armature_cache` | `src/cache/` | `armature_headers`, `armature_platform` |
| `armature_runtime` | `src/runtime/` | `armature_headers`, `armature_tokenizer`, `armature_cache` |
| `armature_server` | `src/server/` | `armature_headers`, `armature_tokenizer`, `armature_platform`, `armature::LLHTTP`, `armature::FMT`, `armature::SIMDJSON` |
| `armature::core` | Umbrella INTERFACE | Links all targets above |

- Public headers under `include/armature/` must never include `simdjson.h`, `llhttp.h`, `fmt/*`, or OS-specific headers.
- `armature_server` depends on `armature_tokenizer` + `include/armature/engine.hpp` only (never concrete engine implementations).
- `examples/starter_engine/` must always build and pass end-to-end contract tests.
