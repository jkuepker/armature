# `armature` — Working State

**Updated:** 2026-12-20 (Overnight `/hybrid-swarm` complete: Phase 0 + Hardening + Phase 4 `armature_format` merged & verified macOS+Linux; Phase 1 `stator` 63/63 PASS on `spark1`; Phase 2 `dynamo` 30/30 PASS + 0-bit `golden-dump` + live HTTP smoke on `endor`)

## Current Focus
- **`armature` (`main`):** Phases 0 + Core Hardening + Phase 4 (`armature_format` + CMake packaging) are **COMPLETE, reviewed, merged, and verified (7/7 `ctest`, 0 warnings)** on both macOS AppleClang 21 (`endor`, `fleetq #20454`) and Linux GCC 13.3.0 (`spark2`, `fleetq #20455`).
- **Phase 1 (`stator`):** Ready to merge from `/opt/code/stator/.worktrees/armature-adopt` (`cc5e99c`, **63/63 `ctest` PASS** on `spark1` `fleetq #20445`, cross-model signed off).
- **Phase 2 (`dynamo`):** Ready to merge from `/opt/code/dynamo/.worktrees/armature-adopt` (`b7f2f8e9`, **30/30 `ctest` PASS** on `endor` `fleetq #20448`, **0-bit `golden-dump`** parity + live `dynamo-serve` smoke `fleetq #20452`, cross-model signed off).
- **Phase 3 (`magneto`):** Deferred until uncommitted `p33` + `nemochonk` WIP on `/opt/code/magneto` (`main`) is committed.

## Completed & Key Decisions
- Architecture & extensibility plan locked in [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- **`armature` `main` (`4ee5137` + `STATE.md`):**
  - All 6 pure-C++20 static libraries (`armature_platform`, `armature_tokenizer`, `armature_cache`, `armature_runtime`, `armature_server`, `armature_format`) + umbrella `armature::core` + standalone `examples/starter_engine/CMakeLists.txt` + `ARMATURE_INSTALL` (`install()` + `ArmatureConfig.cmake`).
  - **Core Hardening (`cc0a9dc`, cross-model signed off):**
    - Checked `uint64_t` arithmetic/overflow guards in `KVPoolGeometry::compute` & `AlignedBuffer` (`src/cache/cache_common.cpp`).
    - `fstat` file-size & upper-bound payload validation before allocating in `SsdStore::read_leaf_snapshot` + `ConfigSnapshot` lock safety (`src/cache/ssd_store.cpp`, `src/platform/direct_io.{hpp,cpp}`).
    - $O(L \log L)$ min-heap `bpe_piece_large()` (>128 B), early `kMaxSafeVocabSize` + integer checks, and strict UTF-8/base64 checks in `src/tokenizer/nemochonk_loader.cpp`.
    - Copy-and-unlock before invoking custom factories in `tokenizer_registry.cpp` & `parser_factory.cpp`; chunk-invariant runaway header check + `tool_call_index` in `muse_glimmer_parser.cpp`; `saw_call_id_` fallback in `nemochonk_parser.cpp`; duplicate active `request_id` rejection in `dp_router_engine.cpp`; zero homelab mentions across `include/` and `src/`.
    - `SuffixAutomaton::last_match_len()` override matching `dynamo` semantics (`src/cache/suffix_automaton.cpp`).
    - 8 new deterministic-seed randomized property tests in `tests/property/prop_armature_core.cpp`.
  - **Phase 4 `armature_format` & CMake packaging (`b924938` + `9bddf72`, cross-model signed off):**
    - Pure C++20 `include/armature/format.hpp` with byte-exact `static_assert(sizeof/offsetof)` proofs for `STATOR01`/`DYNAMO01` v1/v2 (`BundleHeader`, `BundleTensorDesc`, `BundleModelDims`, `DynamoQMeta`, `FitqMeta`), 16 B `FitqPrefix`, and 8 B `SafetensorsPrefix`.
    - `src/format/{bundle_header,fitq_meta,safetensors_meta}.cpp` (strict `keys_unique()` on every FITQ JSON object, v2 `aux_offset` 128 B alignment, portable overflow checks, 100/128 MiB header caps) + `tests/unit/test_format.cpp` + `tests/property/prop_format.cpp` (128-bit oracle).
  - **Combined Verification (0 warnings under `-DARMATURE_WERROR=ON`, Release):**
    - macOS AppleClang 21 (`endor`, `fleetq #20454`): **7/7 `ctest` PASS (`0.46 s`)**.
    - Linux GCC 13.3.0 (`spark2`, `fleetq #20455`, `earlyoom: active`, 79 GB avail): **7/7 `ctest` PASS (`0.15 s`)**.
- **Phase 1 (`stator`, `/opt/code/stator/.worktrees/armature-adopt`, branch `armature-adopt` @ `cc5e99c`, pinned `armature` `85b6ea3`):**
  - `+587 / -14,573` (~14K net LOC removed); 0 host/nvcc warnings (`-DSTATOR_WERROR=ON`, CUDA 13.0.88 `sm_121a`, GCC 13.3.0); **`63/63` (`62 passed, 1 intentional --gpu skip`) `ctest` PASS on `spark1`** (`fleetq #20445`, `195.16 s`, `earlyoom: active`, 81–83 GB avail). Cross-model signed off.
- **Phase 2 (`dynamo`, `/opt/code/dynamo/.worktrees/armature-adopt`, branch `armature-adopt` @ `b7f2f8e9`, pinned `armature` `cc0a9dc`):**
  - `+612 / -12,460` (~12K net LOC removed); 0 warnings (`-DDYNAMO_WERROR=ON`, AppleClang 21); **`30/30` `ctest` PASS on `endor`** (`fleetq #20448`, `640.34 s`); **0-bit diff `QWEN4_GOLDEN_DUMP_IDENTICAL_0BIT`** on `qwen4-35b-a3b-dynamoq-q4.dynamo` + live `dynamo-serve` HTTP/Prometheus smoke on `muse-glimmer-1.5-30b-nvfp4.dynamo` (`fleetq #20452`, 16 s). Cross-model signed off.

## Open Questions / Blockers
- Kept `/opt/code/stator/.worktrees/armature-adopt` (`cc5e99c`) and `/opt/code/dynamo/.worktrees/armature-adopt` (`b7f2f8e9`) intact because both adoption branches are unmerged and ready for review/merge.
- `stator` `cc5e99c` currently pins `armature` `85b6ea3`; optionally bump to `armature/main` (`4ee5137`+) and run live `stator-serve` smoke on `spark1` when ready to merge.
- `magneto` (`main` @ `58bd675`) has uncommitted `p33` + `nemochonk` WIP; Phase 3 should start after that WIP is committed.
- `engine-spec/engine-parity.yaml`: backward-compatible `shared_runtimes:` + `engines[].armature:` schema proposal drafted (not committed).

## Next Steps
1. Merge Phase 1 (`stator` `armature-adopt` @ `cc5e99c`) and Phase 2 (`dynamo` `armature-adopt` @ `b7f2f8e9`) into their respective `main` branches (and optionally bump their `third_party/armature` pins to `main` head for Phase 4 `armature_format`), then remove both `.worktrees/armature-adopt` worktrees.
2. Once `magneto`'s `p33` + `nemochonk` WIP is committed, execute Phase 3 (`magneto` adoption in `/opt/code/magneto/.worktrees/armature-adopt`).
3. Apply the approved `engine-spec/engine-parity.yaml` `shared_runtimes` + `engines[].armature` tracking schema.
