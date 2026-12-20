# `armature` — Working State

**Updated:** 2026-12-19 (Phase 0 complete & verified on both macOS AppleClang 21 and Linux GCC 13.3.0)

## Current Focus
- **Phase 0 (Standalone `armature` Core):** **COMPLETE** — verified with 0 warnings (`-DARMATURE_WERROR=ON`) and `5/5 ctest PASS` on both macOS arm64 (`endor`) and Linux aarch64 (`spark2`, `fleetq #20383`), covering all 5 model frontends (`inkling2`, `qwen4`, `deepseek_v41`, `muse_glimmer`, `nemochonk`).
- **Next:** Phase 1 adoption in `/opt/code/stator/.worktrees/armature-adopt` (`third_party/armature` submodule).

## Completed & Key Decisions
- Architecture & extensibility plan locked in [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- Implemented all 5 pure-C++20 static libraries (`armature_platform`, `armature_tokenizer`, `armature_cache`, `armature_runtime`, `armature_server`) + umbrella `armature::core`:
  - String-keyed open registries (`ModelRegistry`, `register_tokenizer_kind`, `register_chat_template`, `register_stream_parser`) — zero closed model/tokenizer enums.
  - Zero GPU headers or physical memory assumptions; portable `F_NOCACHE` (macOS) / `O_DIRECT`+`POSIX_FADV_DONTNEED` (Linux) direct-I/O and low-latency socket shims in `src/platform/`.
  - All 5 model frontends ported cleanly (`inkling2`, `qwen4`, `deepseek_v41`, `muse_glimmer`, `nemochonk`):
    - Synced `dynamo`'s reviewed `muse_glimmer` fixes: `enable_thinking=false` system directive + `to=user<|message|>` prefill (when no tools), effort precedence, parser `allow_role_prefix_` fix, and `kMaxSafeVocabSize` loader guard.
    - Ported `magneto`'s `nemochonk` Tekken v15 tokenizer (`nemochonk_loader.cpp` with transparent lookup + `VocabFastView` for fast `JsonSchemaGrammar`), Mistral instruct chat template (`templates/nemochonk_template.cpp`), and `[THINK]`/`[TOOL_CALLS]` parser (`parsers/nemochonk_parser.cpp`).
  - Generalized `DpRouterEngine` (`DP=N` prefix-sticky routing), `RadixTree`, `Scheduler`, `SuffixAutomaton`, `AdaptiveSpecState`, BLAKE3, and `SsdStore`.
  - Parameterized `PrometheusSnapshot` (`metric_prefix` + `extra_metrics`, strictly omitting `vllm:spec_decode_*` when `spec_enabled == false`) and `ServerInfo` (`extra_fields`).
  - Standalone `examples/starter_engine/` (`armature-reference` + copyable `CMakeLists.txt`) verified via out-of-tree subproject build.
- **Verification (0 compiler warnings under `-Wall -Wextra -Wno-unused-parameter -Werror`):**
  - **macOS arm64 (`endor`, AppleClang 21.0.0, Homebrew deps):** `5/5 ctest PASS (0.28 s)` + standalone `examples/starter_engine` build PASS.
  - **Linux aarch64 (`spark2`, GCC 13.3.0, FetchContent deps, `fleetq #20383`, `earlyoom: active`):** `5/5 ctest PASS (0.05 s)`.
  - Suites: `test_cache_and_runtime`, `test_model_frontends`, `test_server_contract`, `test_tokenizer_and_grammar`, `prop_armature_core` (includes `tekken_pretokenize` lossless-partition and `MuseGlimmerParser` chunk-invariance property tests).

## Open Questions / Blockers
- None for Phase 0.

## Next Steps
1. Phase 1: Add `third_party/armature` submodule in `/opt/code/stator/.worktrees/armature-adopt` and verify `spark_sync_build.sh` (`-DSTATOR_WERROR=ON`) + full `ctest` + live contract tests.
2. Phase 2: Adopt in `/opt/code/dynamo/.worktrees/armature-adopt` (verify 0-bit `golden-dump` parity).
3. Phase 3: Adopt in `/opt/code/magneto/.worktrees/armature-adopt` (verify CPU + GPU gates).
4. Phase 4: Optional `armature_format` metadata layer + `/opt/code/engine-spec`.
