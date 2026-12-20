# `armature` — Working State

**Updated:** 2026-12-20 (Tracks 1–4 COMPLETE: live cross-engine parity + `localeval` refresh, `stator` `dsv41-opt` landed on `main`, Wave 4 high-throughput `SsdStore` + full `magneto` `ssd_store`/`radix_tree` deduplication landed, CI workflows staged on `ci-workflow` branches, legacy SSD caches pruned, all 5 repos pushed to `origin/main`)

## Current Focus
- **100% CPU serving, tokenizer, cache, runtime, and format deduplication is COMPLETE across all three GPU engines (`stator`, `dynamo`, `magneto`)**:
  - **`armature`** (`main`, latest code commit `42f8fbb` + this `STATE.md`, pushed to `origin/main`):
    - **Wave 4 (`42f8fbb`, cross-model signed off):** Added opt-in `SsdChecksumMode::Strided16K` (matching `magneto` byte-for-byte, persisted in header flags), multi-threaded striped tail `pread` (>= 4 MiB payloads with deadlock-preventing thread-local guard), `RingSnapshotMeta` (`swa_rows`, `draft_ctx_rows`, `kv_dtype`, `has_draft_state`), and zero-copy `read_leaf_snapshot_into()`. Verified 0 warnings & **8/8 `ctest` PASS** on macOS AppleClang 21 (`endor`, `fleetq #20562`, `1.72 s`) and Linux GCC 13.3.0 (`spark2`, `fleetq #20564`, `1.42 s`, 79 GiB avail).
    - **CI workflow (`ci-workflow` branch @ `c1e9cf2`, signed off):** Verified `.github/workflows/ci.yml` (Ubuntu GCC/Clang + macOS Clang, `-DARMATURE_WERROR=ON`, `ctest`, `cmake --install`, `find_package(Armature)` consumer). Held on local branch `ci-workflow` because the current GitHub OAuth token lacks `workflow` scope (`gh auth refresh -s workflow` to push).
  - **`stator`** (`main` @ `6db9a93`, `third_party/armature` @ `3d71ff1`, pushed):
    - **Track 1 (`fleetq #20557`, `spark1`):** `qwen4` NVFP4 1× `contract_check.py` 8/8 PASS (`off` + `mtp`), `t0_parity.py` 5/5 exact, `localeval speed` 16K PF `5,676` (4K marg `7,361`) / dec `132.4..121.2 tok/s` (`unanimis 89d3ad7d`), `GSM8K-25` `0.880` (`22/25`) @ `138.2 tok/s` (`unanimis 30e34c48`); `muse-glimmer-1.5` `contract_check.py` 8/8 PASS (`enable_thinking=false` `reasoning_tokens=0`).
    - **Track 2 (`6db9a93`, `dsv41-opt` merged & `.worktrees/dsv41-opt` removed):** 15 DeepSeek-V4.1 Wave 1–2C commits cleanly landed on `main`; 0 warnings (`-DSTATOR_WERROR=ON`), `./scripts/check_kernel_prefixes.sh` OK, **62/63 passed, 0 failed, 1 expected `--gpu` skip** on `spark1` (`fleetq #20559` + `spark1:~/code/stator/build` synced & verified `#20561`, `238.25 s`, `earlyoom: active`, 83 GiB avail). Live `TP=2` `dsv41` remains blocked on wedged `spark2:/mnt/models` NFS (`rank1.stator` not locally staged on `spark2`).
  - **`dynamo`** (`main` @ `5600085`, `third_party/armature` @ `3d71ff1`, pushed):
    - **Track 1 (`fleetq #20555`, `endor`):** `qwen4` DynamoQ-Q4 `contract_check.py` 8/8 PASS (`off` + `mtp`), `t0_parity.py` 5/5 exact, `localeval speed` 4K PF `3,911` (marg `3,964`) / dec `119.4..112.4 tok/s` (`unanimis fb7024b7`), `GSM8K-25` `0.960` (`24/25`) @ `164.0 tok/s` (`unanimis e84678da`); `muse-glimmer-1.5` `contract_check.py` 8/8 PASS (`enable_thinking=false` `reasoning_tokens=0`).
    - **Track 3 cleanup:** Pruned 2 orphaned legacy SSD cache dirs (`qwen4_forward_fixture/ssd_cache{,_mtp}`, 3.7M) on `endor`.
  - **`magneto`** (`main` @ `e8f710f`, `third_party/armature` @ `42f8fbb`, pushed):
    - **Track 1 (`fleetq #20553`, `tatooine`, `radiance` restored):** `qwen4` FITQ-v1.0.3 TP=2 + `DFlash2-FITQ-t6`: `contract_check.py` 8/8 PASS (`off` + `dflash`), `t0_parity.py` 5/5 exact, `localeval speed` 16K PF `10,384` (marg `10,779`) / dec `216.8..177.4` (peak `479.2 tok/s`, `unanimis b416ac49`), `GSM8K-25` `0.880` (`22/25`) @ `349.3 tok/s` (`unanimis 96e18f5f`); `inkling-2-mini` `contract_check.py` 7/8 PASS (noted `inkling2_template.cpp` ignores `enable_thinking=false`).
    - **Track 3 (`e8f710f`, `+609 / -1,350`, 9 files):** Migrated the final remaining `core/cache/{ssd_store,radix_tree}.cpp` onto `armature::cache` (`SsdChecksumMode::Strided16K`, striped tail `pread`, `RingSnapshotMeta`, `read_leaf_snapshot_into`, `RadixPrefixTree`). Verified 0 warnings, 193/193 targets, **7/7 `ctest -L cpu` PASS** (`fleetq #20565`/`#20566`, `1.05 s`) and synced to `tatooine:/data/src/magneto/build`.
  - **`engine-spec`** (`main`, pushed to `https://github.com/jkuepker/engine-spec.git`; CI workflow on local branch `ci-workflow` @ `a43abc9`).

## Completed & Key Decisions
- Architecture blueprint: [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- **Total cumulative net deduplication across all 3 GPU engines (Waves 1–4):** `+5,169 / -46,590` (**~41,421 net lines of duplicated C++ eliminated**) with zero warnings, zero GPU/Obj-C++/OS header leaks in `include/armature/`, and zero homelab coupling.
- **All temporary worktrees removed** across `stator`, `dynamo`, and `magneto`. Standing fleet services (`spark1-vllm`, `spark2-vllm`, `radiance`, `endor-kev`, `endor-tensorfold`) were left running untouched.

## Open Follow-Ups (User Action or Next Sprint)
1. **Push CI workflows:** Run `gh auth refresh -s workflow` and merge/push local branch `ci-workflow` in `/opt/code/armature` (`c1e9cf2`) and `/opt/code/engine-spec` (`a43abc9`).
2. **Optional `inkling2_template.cpp` `enable_thinking=false` fix:** Observed during Track 1 (`magneto` `inkling-2-mini` returned `reasoning_tokens=30`).
3. **Optional `stator` Qwen4 `/server_info` `cuda_graphs_on` flag fix:** Observed during Track 1 (`--no-cuda-graphs` still reported `cuda_graphs_on: true` for Qwen4 while MG15 reported `false`).
4. **Standing fleet cutover / next perf work:** Verified launch commands for all 3 `armature`-backed binaries are ready; specify any fleet role you want cut over, or fix `spark2:/mnt/models` NFS to run live `TP=2` `DeepSeek-V4.1` `localeval`.
