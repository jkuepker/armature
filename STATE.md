# `armature` — Working State

**Updated:** 2026-12-19 (Phase 0 COMPLETE on macOS + Linux; Phase 1 `stator` adoption built & verified on Linux CUDA `spark2`)

## Current Focus
- **Phase 0 (Standalone `armature` Core):** **COMPLETE** (`85b6ea3` on `main`) — 0 warnings (`-DARMATURE_WERROR=ON`) and `5/5 ctest PASS` on both macOS AppleClang 21 (`endor`) and Linux GCC 13.3.0 (`spark2`, `fleetq #20383`), covering all 5 model frontends (`inkling2`, `qwen4`, `deepseek_v41`, `muse_glimmer`, `nemochonk`).
- **Phase 1 (`stator` Adoption):** Implemented and verified on branch `armature-adopt` in `/opt/code/stator/.worktrees/armature-adopt` (unmerged; ready for `spark1` live `/mnt/models` + GPU contract verification and merge to `stator/main`).

## Completed & Key Decisions
- Architecture & extensibility plan locked in [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- **Phase 0 (`armature` `main` @ `85b6ea3`):**
  - All 5 pure-C++20 static libraries (`armature_platform`, `armature_tokenizer`, `armature_cache`, `armature_runtime`, `armature_server`) + umbrella `armature::core` + standalone `examples/starter_engine/CMakeLists.txt`.
  - All 5 model frontends: `inkling2`, `qwen4`, `deepseek_v41`, `muse_glimmer` (synced `dynamo`'s reviewed `enable_thinking=false` prefill/directive, effort precedence, `allow_role_prefix_`, and `kMaxSafeVocabSize` fixes), and `nemochonk` (ported `magneto`'s Tekken v15 tokenizer with `VocabFastView`, Mistral instruct chat template, and `[THINK]`/`[TOOL_CALLS]` parser).
  - Aligned `KVPoolGeometry::compute` (exact single-plane `FP8_E4M3` / `FP4_E2M1_G16` latent KV, WHT-128 & index checks), `AlignedBuffer` zero-padded LIFO slab pool, and `*_ple_gather_seconds` Prometheus `# HELP` string with `stator`'s contract (backed by `prop_kv_geometry_contract`, `prop_tekken_pretokenize_lossless`, and `prop_muse_glimmer_parser_chunk_invariance` property tests).
  - **Verification:** macOS AppleClang 21 (`5/5 ctest PASS`, standalone starter build PASS, 0 warnings); Linux GCC 13.3.0 (`spark2`, `fleetq #20383`, `5/5 ctest PASS`, 0 warnings).
- **Phase 1 (`stator` branch `armature-adopt` in `/opt/code/stator/.worktrees/armature-adopt`):**
  - Pinned `third_party/armature` submodule at `85b6ea3`.
  - Deleted duplicated `src/tokenizer/` (25 files), `src/server/{http_server,openai_api,metrics}.cpp`, `src/cache/suffix_automaton.cpp`, `blake3.hpp` implementation, and duplicate `KVPoolGeometry::compute` / `AlignedBuffer` definitions; wired thin `using` aliases and `src/server/stator_server_bridge.cpp`.
  - **Verification (`spark2`, CUDA 13.0.88 / GCC 13.3.0, Release `-DSTATOR_WERROR=ON`, `fleetq #20399`, `earlyoom: active`):**
    - Full 288-target CUDA + C++20 build: **0 warnings** (`76 GB` RAM free post-build).
    - **9/9 non-NFS CPU/contract/property `ctest` PASS:** `test_cache`, `test_format`, `test_tokenizer` (incl. real Inkling-2-Mini @ `145.49 Mtok/s`), `test_dsv41_tokenizer`, `test_muse_glimmer_tokenizer`, `test_server_contract`, `test_registry`, `property/prop_cache_tokenizer`, `property/prop_format_oom`.

- **Phase 4 (`armature_format`, branch `swarm-format-author-9e0a2d6e`):** `include/armature/format.hpp` (byte-exact `static_assert(sizeof/offsetof)` for the shared `STATOR01`/`DYNAMO01` v1/v2 `BundleHeader`/`BundleTensorDesc`/`BundleModelDims`, `DynamoQMeta`/`FitqMeta` overlays, `FitqPrefix`, `SafetensorsPrefix`), `src/format/{bundle_header,fitq_meta,safetensors_meta}.cpp` (`armature_format` STATIC, private `armature::SIMDJSON`, linked into `armature::core`), `ARMATURE_INSTALL` + `ArmatureConfig.cmake` package, `tests/unit/test_format.cpp`, `tests/property/prop_format.cpp`. Notes: stator/dynamo `TokenizerKind` numbering differs (4 = deepseek_v41 vs muse_glimmer) and is mapped per magic; FITQ signature/SHA-256 values are format-checked, not recomputed. **Verified on macOS (`endor`, AppleClang): 0 warnings, 7/7 ctest PASS, install + `find_package(Armature)` consumer + embedded starter build PASS. Linux GCC (`spark2`) gate NOT yet run** (rsync/ssh from the authoring session was denied).

## Open Questions / Blockers
- Phase 4 Linux GCC gate on `spark2` (`-DARMATURE_WERROR=ON`, `ctest`) still to be run.
- `spark2`'s `/mnt/models` NFS mount timed out on `ls` (`exit=124`), so `/mnt/models`-dependent tests (`prop_qwen4_dflash_parity` P1/P2 and real-checkpoint Qwen4/DSV41 sections) were not run on `spark2`; run the full `scripts/spark_sync_build.sh` + live `/v1/chat/completions` & `/metrics` gate on `spark1` once `#20371` / `#20375` clear.
- `/opt/code/stator/.worktrees/armature-adopt` kept intentionally (holds unmerged Phase 1 branch `armature-adopt`).

## Next Steps
1. Finish Phase 1 gate on `spark1`: run `scripts/spark_sync_build.sh` from `/opt/code/stator/.worktrees/armature-adopt`, verify full `ctest` (including real `/mnt/models` checkpoints + GPU tests) and live `stator-serve` contract, then merge `armature-adopt` into `stator/main` and remove the worktree.
2. Phase 2: Adopt `third_party/armature` in `/opt/code/dynamo/.worktrees/armature-adopt` (verify 0 warnings + `ctest` + 0-bit `golden-dump` parity).
3. Phase 3: Adopt `third_party/armature` in `/opt/code/magneto/.worktrees/armature-adopt` (verify CPU + GPU gates on `tatooine`).
4. Phase 4: Optional `armature_format` metadata layer + `/opt/code/engine-spec`.
