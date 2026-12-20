# `armature` — Working State

**Updated:** 2026-12-20 (Overnight `/hybrid-swarm` COMPLETE: `armature` Phases 0 + Core Hardening + Phase 4 merged & pushed; Phases 1–3 (`stator`, `dynamo`, `magneto`) ALL cross-model signed off, hardware-verified, and landed cleanly on `main` @ `third_party/armature` `b2a34a5`)

## Current Focus
- **All 4 repos are live and verified on `main`:**
  - **`armature`** (`main` @ `b2a34a5` + this `STATE.md` commit, pushed to `origin/main`): Phases 0 + Core Hardening + Phase 4 (`armature_format` + CMake packaging) verified **7/7 `ctest` PASS, 0 warnings** on macOS AppleClang 21 (`endor`, `fleetq #20454`) and Linux GCC 13.3.0 (`spark2`, `fleetq #20455`), plus `cmake --install` + `find_package(Armature)` consumer (`fleetq #20438`).
  - **Phase 1 — `stator`** (`main` @ `1591b7b`, `third_party/armature` @ `b2a34a5`): `+587 / -14,573` (~14.0K net LOC removed); 0 host/nvcc warnings (`-DSTATOR_WERROR=ON`, CUDA 13.0.88 `sm_121a`, GCC 13.3.0); **63/63 `ctest` PASS** (`62 passed, 1 intentional --gpu skip`) on `spark1` (`fleetq #20461`, `231.72 s`), 6/6 post-merge `wave-g8b` targeted tests (`fleetq #20486`, `3.32 s`), and **live `stator-serve` HTTP/Prometheus/chat smoke PASS** on `muse-glimmer-1.5-30b-nvfp4.stator` (`fleetq #20488`, `earlyoom: active`, 67 GB avail, zero `vllm:spec_decode_*` leak, `enable_thinking=false` -> `"4"`). Cross-model signed off.
  - **Phase 2 — `dynamo`** (`main` @ `e33b695`, `third_party/armature` @ `b2a34a5`): `+609 / -12,458` (~11.8K net LOC removed); 0 warnings (`-DDYNAMO_WERROR=ON`, AppleClang 21); **30/30 `ctest` PASS** on `endor` (`fleetq #20460`, `612.68 s`), **`QWEN4_GOLDEN_DUMP_IDENTICAL_0BIT`** (`qwen4-35b-a3b-dynamoq-q4.dynamo`, `fleetq #20468`), live `dynamo-serve` HTTP/Prometheus smoke (`muse-glimmer-1.5-30b-nvfp4.dynamo`, `fleetq #20452`), and fresh `/opt/code/dynamo/build` rebuilt on `main` (`fleetq #20470`). Cross-model signed off.
  - **Phase 3 — `magneto`** (`main` @ `a7077d3`, `third_party/armature` @ `b2a34a5`): `+1,250 / -10,175` (~8.9K net LOC removed); 0 warnings (`ARMATURE_ALLOW_FETCHCONTENT=OFF`, offline dep bridge, zero HIP leakage); **7/7 `ctest -L cpu` PASS** (`fleetq #20482`, `1.05 s`) and **12/12 `ctest -L gpu` PASS** (`fleetq #20483`, `351.71 s`) on `tatooine` (`2x R9700`, `radiance` restored UP & healthy). Cross-model signed off.

## Completed & Key Decisions
- Architecture & extensibility blueprint: [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- **Net deduplication across all 3 engines:** `+2,446 / -37,206` (~34,760 net LOC eliminated) while keeping 0 warnings, 0 GPU/OS header leaks in `include/armature/`, and 0 homelab references in `armature`.
- **`armature` Core Hardening (`cc0a9dc`) & Phase 4 `armature_format` (`4ee5137`):**
  - Checked `uint64_t` overflow guards in `KVPoolGeometry::compute` & `AlignedBuffer`; `fstat` + payload cap in `SsdStore::read_leaf_snapshot`; $O(L \log L)$ min-heap `bpe_piece_large()` + UTF-8/base64/vocab validation in `nemochonk_loader.cpp`; unlock-before-callback in registries; chunk-invariant header cap + `tool_call_index` in `muse_glimmer_parser.cpp`; `saw_call_id_` fallback in `nemochonk_parser.cpp`; duplicate `request_id` rejection in `dp_router_engine.cpp`; `SuffixAutomaton::last_match_len()`; 8 deterministic-seed property tests in `tests/property/prop_armature_core.cpp`.
  - Pure C++20 `include/armature/format.hpp` (`STATOR01`/`DYNAMO01` v1/v2, `FitqPrefix`, `SafetensorsPrefix` with byte-exact `static_assert(sizeof/offsetof)`), `src/format/{bundle_header,fitq_meta,safetensors_meta}.cpp` (strict `keys_unique()`, v2 `aux_offset` 128 B alignment), `cmake/ArmatureConfig.cmake.in` + `ARMATURE_INSTALL`, `tests/unit/test_format.cpp`, `tests/property/prop_format.cpp`.
- **Intentional Engine-Specific Retentions:**
  - `magneto` intentionally retains `models/qwen4/src/qwen4_chat.cpp` (`"Reasoning effort is set to..."` system turn + tool-arg canonicalization) for `T=0` parity while delegating the Qwen4 tokenizer core and all of Nemochonk (Tekken v15 + Mistral chat + `[THINK]`/`[TOOL_CALLS]` parser) to `armature`.
  - `dynamo` explicitly rejects unsupported `FP8_E4M3` / `FP4_E2M1_G16` in `KVCacheManager::create()` (`ErrorCode::Unsupported`).
- **Worktrees:** All three adoption worktrees (`.worktrees/armature-adopt` in `stator`, `dynamo`, `magneto`) have been cleanly removed and all three main checkouts have `third_party/armature` initialized and registered at `b2a34a5`.

## Open Questions / Blockers
- **Remote pushes for consumer repos:** Only `/opt/code/armature` `main` has been pushed to `origin/main` (required by submodule pointers). Local `main` commits in `stator` (`1591b7b`), `dynamo` (`e33b695`), and `magneto` (`a7077d3`) await user OK before pushing to remotes.
- **`spark1:~/code/stator` untouched:** Another agent (`mg-g8ab` / `wave-g9b` worktree) was actively running `nsys` profiles on `spark1`, so `stator` verification used isolated `spark1:~/code/stator-armature-adopt` without touching `spark1:~/code/stator`. Sync `spark1:~/code/stator` via `scripts/spark_sync_build.sh` when ready.
- **`engine-spec/engine-parity.yaml`:** Backward-compatible `shared_runtimes:` + per-engine `armature:` schema proposal is drafted (not applied, awaiting user approval per `engine-spec/AGENTS.md`).

## Next Steps
1. Review and push `stator` (`1591b7b`), `dynamo` (`e33b695`), and `magneto` (`a7077d3`) `main` branches to their remotes when ready.
2. Optionally migrate `stator`, `dynamo`, and `magneto` binary format headers (`STATOR01`/`DYNAMO01`/`FITQ`/`safetensors`) onto `armature_format` (already built & verified in `armature` `b2a34a5`).
3. Approve/apply the `engine-spec/engine-parity.yaml` `shared_runtimes` + `engines[].armature` tracking block if desired.
