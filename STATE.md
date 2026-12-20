# `armature` — Working State

**Updated:** 2026-12-19 (Phase 0 macOS build & `ctest` gate PASS)

## Current Focus
- **Phase 0 (Standalone `armature` Core):** Complete and verified on macOS (`endor`, AppleClang 21, Release `-DARMATURE_WERROR=ON`). Ready for initial commit, Linux CPU verification (`spark1` / `tatooine` CPU container), and Phase 1 adoption in `stator`.

## Completed & Key Decisions
- Architecture & extensibility plan locked in [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- Implemented all 5 pure-C++20 static libraries (`armature_platform`, `armature_tokenizer`, `armature_cache`, `armature_runtime`, `armature_server`) + umbrella `armature::core`:
  - String-keyed open registries (`ModelRegistry`, `register_tokenizer_kind`, `register_chat_template`, `register_stream_parser`) — zero closed model/tokenizer enums.
  - Zero GPU headers or physical memory assumptions; portable `F_NOCACHE` (macOS) / `O_DIRECT`+`POSIX_FADV_DONTNEED` (Linux) direct-I/O and low-latency socket shims in `src/platform/`.
  - All 26 Stator/Dynamo tokenizer, pretokenizer, template, parser, and JSON-grammar TUs ported cleanly (`inkling2`, `qwen4`, `deepseek_v41`, `muse_glimmer`).
  - Generalized `DpRouterEngine` (`DP=N` prefix-sticky routing), `RadixTree`, `Scheduler`, `SuffixAutomaton`, `AdaptiveSpecState`, BLAKE3, and `SsdStore`.
  - Parameterized `PrometheusSnapshot` (`metric_prefix` + `extra_metrics`, strictly omitting `vllm:spec_decode_*` when `spec_enabled == false`) and `ServerInfo` (`extra_fields`).
  - Minimal `examples/starter_engine/` (`armature-reference`) demonstrating third-party backend integration.
- **Verification (`endor`, macOS arm64, AppleClang 21.0.0, Release `-DARMATURE_WERROR=ON`):**
  - **0 compiler warnings** across all libraries, `armature-reference`, and tests.
  - **`ctest`: 4/4 PASS (0.07 s):** `test_cache_and_runtime`, `test_server_contract` (live TCP HTTP/1.1 + SSE + `/metrics` spec-off/spec-on + `/server_info` `extra_fields`), `test_tokenizer_and_grammar` (open custom registration, UTF-8 stream buffering, JSON canonicalization, `JsonSchemaGrammar`), and `prop_armature_core` (randomized property tests for `RadixTree`, `Scheduler`, `SuffixAutomaton`, `SsdStore` 1-bit corruption rejection, `PrometheusSnapshot`, and `DpRouterEngine`).

## Open Questions / Blockers
- Linux GCC/Clang build & `ctest` verification (`spark1` or `tatooine` CPU slot) not yet run.
- `nemochonk` Tekken tokenizer/chat (from `magneto/models/nemochonk/src/`) and `muse_glimmer_template.cpp` `enable_thinking=false` prefill fix queued before Phase 3 (`magneto` adoption).

## Next Steps
1. Commit Phase 0 initial scaffold on `main` (and push if remote is configured).
2. Verify clean Linux Release `-DARMATURE_WERROR=ON` build + `ctest` via `fleetq --load cpu` on `spark1` or `tatooine`.
3. Phase 1: Add `third_party/armature` submodule in `/opt/code/stator/.worktrees/armature-adopt` and verify `spark_sync_build.sh` + live contract tests.
4. Phase 2: Adopt in `/opt/code/dynamo` (verify 0-bit `golden-dump` parity).
5. Phase 3: Adopt in `/opt/code/magneto` (port `nemochonk` tokenizer/chat first, verify CPU + GPU gates).
