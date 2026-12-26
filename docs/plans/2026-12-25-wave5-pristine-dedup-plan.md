# Wave 5 — Pristine CPU Deduplication & Hygiene Plan (`armature` ↔ `magneto` / `dynamo` / `stator`)

**Date:** 2026-12-25  
**Status:** Planned (deferred — do not execute until requested)  
**Scope:** Eliminate the final ~10% of duplicated pure-CPU code and hygiene drift identified during the 2026-12-25 cross-engine audit after achieving 100% core model parity (`NemoChonk`, `Muse-Glimmer-1.5`, `Qwen4`, `Inkling2`).

---

## 1. Objectives

1. Remove all remaining standalone pure-CPU duplicates in `dynamo`, `stator`, and `magneto` by promoting their shared logic into `armature`.
2. Ensure the `kv_pool.cpp` radix-ownership / `pages_used` / async-SSD-writeback invariants (`stator` `88f993a` / `45fad99`, `dynamo` `d4874eb`) are unified in one tested `armature` state machine — eliminating manual 3-way bug backports.
3. Align all three engines on the latest `armature` `HEAD` (`d27bcb1+`, including `inkling2_template.cpp` `enable_thinking=false` 8/8 parity) and remove remaining stale directories/branches.

---

## 2. Work Breakdown (Ordered Waves)

### Track A — `armature` Additions (Pure C++20, Zero GPU/OS Header Leaks)

1. **Shared Hashing (`armature_format` / `armature_cache`):**
   - Expose incremental `Blake3Hasher` + `xxh64` (already present internally in `armature`) behind a clean `include/armature/format.hpp` or `include/armature/hash.hpp` surface.
   - Replaces:
     - `/opt/code/dynamo/src/format/hash.cpp` (`326L`, 0 `armature` refs)
     - `/opt/code/stator/src/format/hash.cpp` (`378L`, 0 `armature` refs)
2. **Shared Bundle `json_meta` (`armature_format`):**
   - Promote the `simdjson`-backed v2 bundle JSON metadata lookup & validation logic into `src/format/bundle_json_meta.cpp` (preserving pure-C++20 public headers under `include/armature/format.hpp`).
   - Replaces:
     - `/opt/code/dynamo/src/format/json_meta.cpp` (`296L`, 0 `armature` refs)
     - `/opt/code/stator/src/format/json_meta.cpp` (`299L`, 0 `armature` refs)
3. **Shared `LogicalKvPool` (`armature_cache`):**
   - Extract the pure-CPU logical page table, refcounting, free-list accounting (`from_free`), `publish_radix_page_locked` + `radix_owner_` map, eviction policy, and async SSD writeback ownership verification into `armature::cache::LogicalKvPool`.
   - Keep physical device KV allocation and H2D/D2H page gather/scatter strictly behind a narrow engine-provided `KvPageTransferBackend` callback interface (preserving `AGENTS.md` §1.1 zero-GPU-memory invariant).
   - Port the 12+ concurrency & TSan property tests from `stator` (`prop_cache_tokenizer.cpp`) and `dynamo` (`test_cache.cpp`) into `armature/tests/property/`.
   - Slims down:
     - `/opt/code/dynamo/src/cache/kv_pool.cpp` (`1,265L`)
     - `/opt/code/stator/src/cache/kv_pool.cpp` (`1,366L`)
     - `/opt/code/magneto/core/cache/kv_pool.cpp` (`2,002L`) — also resolves the unaudited `magneto` `kv_pool.cpp` concurrency gap.
4. **Shared `RecurrentPrefixCache` (`armature_cache`):**
   - Generalize the L1 host-RAM LRU + L2 `O_DIRECT`/`F_NOCACHE` SSD opaque-blob prefix cache (with BLAKE3 checksums and aligned staging) on top of `armature::cache::SsdStore`.
   - Replaces duplicated LRU + `O_DIRECT` file-header boilerplate in:
     - `/opt/code/magneto/models/qwen4/src/qwen4_prefix_cache.cpp` (`734L`)
     - `/opt/code/magneto/models/nemochonk/src/nemochonk_prefix_cache.cpp` (`432L`)
   - Ready for `dynamo` and `stator` NemoChonk v2 prefix caching with zero copy-paste.
5. **Optional FITQ Container / SHA-256 Consolidation (`armature_format`):**
   - Evaluate lifting pure-CPU SHA-256 verification and FITQ container validation shared between `/opt/code/magneto/core/runtime/formats/fitq_reader.cpp` (`1,340L`) and `/opt/code/dynamo/src/format/fitq_container.cpp` (`768L`) into `armature::format`, keeping only VRAM/Metal residency planners in each engine.

### Track B — Downstream Engine Cleanup & Pin Sync

1. **`magneto`:**
   - Migrate `/opt/code/magneto/models/qwen4/src/qwen4_chat.cpp` (`378L`, 0 `armature` refs) onto `armature`'s `qwen4_template.cpp` + `qwen4_parser.cpp` and verify 100% `T=0` bitwise parity on `Qwen4`.
   - Adopt `LogicalKvPool` and `RecurrentPrefixCache` (fixing any latent `kv_pool.cpp` radix/SSD races in the process).
   - Bump `third_party/armature` past `d27bcb1`, re-run `inkling-2-mini` `contract_check.py` to confirm **8/8 PASS** (`enable_thinking=false` `reasoning_tokens=0`), and clear the `inkling-2-mini` `ActiveBlocker` in `engine-parity.yaml`.
2. **`dynamo`:**
   - Drop local `src/format/hash.cpp` and `src/format/json_meta.cpp` in favor of `armature::format`; adopt `LogicalKvPool`.
   - Bump `third_party/armature` past `d27bcb1` and update legacy `v0.18.0` `enable_thinking=false` assertions in `tests/test_tokenizer.cpp` (lines ~455–471) to match top-precedence `"0"` + `<|message_model|><|content_text|>` prefill.
3. **`stator`:**
   - Drop local `src/format/hash.cpp` and `src/format/json_meta.cpp` in favor of `armature::format`; adopt `LogicalKvPool`.
   - Bump `third_party/armature` past `d27bcb1` and update legacy `v0.18.0` `enable_thinking=false` assertions in `tests/common/test_tokenizer.cpp`.
   - Prune stale `/opt/code/stator/.worktrees/dsv41-run/` (Dec 16–17 DeepSeek-V4.1 logs & scripts; remove empty `.worktrees/` if nothing else remains).
4. **CI Workflows & `engine-spec`:**
   - Run `gh auth refresh -s workflow` and merge/push local `ci-workflow` branches in `/opt/code/armature` (`c1e9cf2`) and `/opt/code/engine-spec` (`a43abc9`).
   - Update `/opt/code/engine-spec/engine-parity.yaml` once all 3 engines land Track B.

---

## 3. Verification Gates (When Executed)

- **`armature`:** 0 warnings (`-DARMATURE_WERROR=ON`) on macOS AppleClang + Linux GCC/Clang; all unit + deterministic randomized property tests PASS (including TSan `0` races on `LogicalKvPool` & `RecurrentPrefixCache`); zero GPU/OS/3P/homelab header leaks in `include/armature/`.
- **`magneto` / `dynamo` / `stator`:** 0 warnings (`-Werror`), full CPU + GPU `ctest` PASS, `T=0` bitwise parity on `Qwen4` (confirming `magneto` `qwen4_chat.cpp` removal is lossless), `inkling-2-mini` `contract_check.py` **8/8 PASS**, and `lemonade parity snapshot` clean.
