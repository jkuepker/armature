# `armature` — Working State

**Updated:** 2026-12-25 (Full 3-engine NemoChonk + Muse-Glimmer parity landed & pinned to Wave 4 `42f8fbb`; fixed `inkling2_template.cpp` `enable_thinking=false` prefill + precedence with unit & property tests; standing fleet rolled onto latest engine builds)

## Current Focus
- **100% CPU serving, tokenizer, cache, runtime, and format deduplication is COMPLETE across all three GPU engines (`stator`, `dynamo`, `magneto` — all pinned to `42f8fbb` and pushed):**
  - **`armature`** (`main`, pushed to `origin/main`):
    - **`inkling2_template.cpp` `enable_thinking=false` fix (2026-12-25, per `magneto` `a7051d66`):** Promoted `enable_thinking == false` to top precedence (mirroring `muse_glimmer_template.cpp`) and, when thinking is disabled (`enable_thinking == false`, or unset with explicit `"none"`/`0.0`), `add_generation_prompt == true`, `tools.empty()`, and the trailing message is not `"assistant"`, prefills `<|message_model|><|content_text|>` (`ids_.msg_model`, `ids_.content_text` in `encode_chat()`) so `InklingReasoningStreamParser` routes output directly to `DeltaChannel::Content` with `reasoning_tokens == 0`. Added unit tests (`test_model_frontends::test_inkling2_thinking_and_parser`) and 200-trial randomized property test (`prop_armature_core::prop_inkling2_thinking_disable_and_parser`). Verified 0 warnings (`-DARMATURE_WERROR=ON`) & **8/8 `ctest` PASS** (`1.78 s`, AppleClang).
    - **Wave 4 (`42f8fbb` + `8fdda46`):** Opt-in `SsdChecksumMode::Strided16K`, multi-threaded striped tail `pread`, `RingSnapshotMeta`, zero-copy `read_leaf_snapshot_into()` + unit tests.
    - **CI workflow (`ci-workflow` branch @ `c1e9cf2`, signed off):** Held locally until GitHub OAuth token has `workflow` scope (`gh auth refresh -s workflow`).
  - **Engine Parity & Standing Fleet (2026-12-25, [engine-parity.yaml](file:///opt/code/engine-spec/engine-parity.yaml) @ `0f74124`):**
    - **`magneto`** (`7bc3959`, `armature @ 42f8fbb`): NemoChonk Phase 2 W5–W6 + Muse-Glimmer Phase 3 (`91.0` BB, `0.960` GSM8K, `contract_check 8/8`). `tatooine-pm` live on `7bc3959` with hybrid RAM/SSD prefix cache (`--ram-cache-gb 8 --ssd-cache-dir /var/cache/magneto-pm`).
    - **`stator`** (`a2ee70f`, `armature @ 42f8fbb`): NemoChonk native `2× GB10 TP=2` RoCEv2 (`0.960` GSM8K, `55.9–57.4` tok/s) + Muse-Glimmer G11–G13 + `kv_pool` fixes + Qwen4 `--no-cuda-graphs` fix. `spark1-architect` and `spark2-coder` live on `a2ee70f`.
    - **`dynamo`** (`25504a4`, `armature @ 42f8fbb`): NemoChonk `nc95b-v1.0.0` (`0.960` GSM8K, `43.8–38.1` tok/s) + Qwen4 Phase W (`v2.6.0`) + `kv_pool` concurrency fix backport (`32/32` ctest PASS).

## Completed & Key Decisions
- Architecture blueprint: [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- **Total cumulative net deduplication across all 3 GPU engines (Waves 1–4):** `+5,169 / -46,590` (**~41,421 net lines of duplicated C++ eliminated**) with zero warnings, zero GPU/Obj-C++/OS header leaks in `include/armature/`, and zero homelab coupling.

## Open Follow-Ups
1. **Wave 5 Pristine Deduplication & Hygiene (planned, deferred):** See [docs/plans/2026-12-25-wave5-pristine-dedup-plan.md](docs/plans/2026-12-25-wave5-pristine-dedup-plan.md) — promote duplicated `hash.cpp` (BLAKE3+XXH64), `json_meta.cpp`, logical `kv_pool` page-table/radix/SSD coordination (`LogicalKvPool`), and `RecurrentPrefixCache` into `armature`; migrate `magneto` `qwen4_chat.cpp` onto `armature`; bump all 3 engines past `d27bcb1` (updating legacy `v0.18.0` `test_tokenizer.cpp` assertions in `dynamo`/`stator` and verifying `inkling-2-mini` 8/8 `contract_check`); prune stale `stator/.worktrees/dsv41-run/`.
2. **Push CI workflows:** Run `gh auth refresh -s workflow` and merge/push local branch `ci-workflow` in `/opt/code/armature` (`c1e9cf2`) and `/opt/code/engine-spec` (`a43abc9`).
3. **Fix wedged `spark2:/mnt/models` NFS** to unblock live `TP=2` `DeepSeek-V4.1` on `stator`.
