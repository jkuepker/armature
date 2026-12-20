# `armature` — Working State

**Updated:** 2026-12-20 (Wave 3 `/hybrid-swarm` COMPLETE: full production `RadixPrefixTree`/`ContinuousBatchScheduler`/`SsdStore`/`DpRouterEngine` + flavor-aware `armature_format`/FITQ parity landed in `armature` `3d71ff1`, adopted & hardware-verified across `stator`, `dynamo`, `magneto`; `engine-spec` contracts & parity runners live; all 5 repos pushed to `origin/main`)

## Current Focus
- **All 5 repos are clean, cross-model signed off, hardware-verified, and pushed to `origin/main`:**
  - **`armature`** (`main`, engine submodule pin `3d71ff1`):
    - **Wave 3A (`3d71ff1`, cross-model signed off):**
      - `armature::cache` & `armature::runtime` (`0de6048` + `e347fea`): production `RadixPrefixTree` (RAM+SSD placement, token-verified lookup, LRU leaf budget), `ContinuousBatchScheduler` (`simple()` FCFS + `packed_deferred()` whole-prompt packing/aging), `SsdStore` (tail index, batch reads, bounded async writer with atomic `write_pool.m -> wmu` claims, priority reads, `set_force_buffered_io`, `fstat` pre-alloc bounds check), `DpRouterEngine` (fixed callback UAF, lock-ordered selection, rotating tie-breaks, factory validation, terminal-event cancel release), plus `tests/unit/test_cache_production.cpp` & 5 seeded property tests.
      - `armature::format` (`0ef4073` + `9bb575e`): flavor-aware `family_from_wire_id(BundleFlavor, uint16_t)`, `FitqRecordKind::PackedRow`, `FitqSourceFile` entries, `FitqInfo::raw` byte-offset spans + allocation-free `noexcept` `find_json_member_span`, split-trellis `FitqCodeSpec` fields, recursive duplicate-key rejection, `strict_layout` + `gaps`, plus unit & 5 seeded property tests.
      - **Combined Verification (`3d71ff1`, Release `-DARMATURE_WERROR=ON`, 0 warnings):** macOS AppleClang 21 (`endor`, `fleetq #20529`, **8/8 `ctest` PASS in 0.69 s**) & Linux GCC 13.3.0 (`spark2`, `fleetq #20530`, **8/8 `ctest` PASS in 0.30 s**, `earlyoom: active`, 78 GB avail).
  - **`stator`** (`main` @ `b163300`, `third_party/armature` @ `3d71ff1`, pushed):
    - Wave 3B (`b163300`, `+514 / -2,085`, 8 files): delegated `RadixPrefixTree`, `ContinuousBatchScheduler`, and `SsdStore` to `armature::cache`.
    - `spark1` (`sm_121a`, CUDA 13.0.88, `-DSTATOR_WERROR=ON`, `earlyoom: active`, 83 GB avail): 0 warnings, **62/63 passed, 0 failed, 1 expected `--gpu` skip** (`fleetq #20534`, `194.62 s`); synced & rebuilt in `spark1:~/code/stator/build` (`fleetq #20538` + `#20545` rerun of transient `prop_qwen4_tp2` loopback timeout PASS in `7.88 s`); live `stator-serve` smoke verified (`fleetq #20488`).
    - Active worktree `.worktrees/dsv41-opt` cleanly rebased onto `main` `b163300` -> `6db9a93` (`third_party/armature` @ `3d71ff1`, zero `CudaError` refs).
  - **`dynamo`** (`main` @ `5600085`, `third_party/armature` @ `3d71ff1`, pushed):
    - Wave 3B (`5600085`, `+536 / -2,081`, 10 files): delegated `RadixPrefixTree`, `ContinuousBatchScheduler`, `SsdStore`, `align_resume_len_bitwise`, and `fitq_container.cpp` raw JSON member spans to `armature`.
    - `endor` (AppleClang 21, `-DDYNAMO_WERROR=ON`): 0 warnings, **30/30 `ctest` PASS** (`fleetq #20535`, `654.01 s`); `/opt/code/dynamo/build` rebuilt on `main` (`fleetq #20548`, 4/4 `cache|format|server` PASS in `3.15 s`); 0-bit `golden-dump` (`#20468`) & live `dynamo-serve` smoke (`#20452`) verified.
  - **`magneto`** (`main` @ `bb6f7f2`, `third_party/armature` @ `3d71ff1`, pushed):
    - Wave 3B (`bb6f7f2`, `+707 / -2,261`, 11 files): delegated `DpRouterEngine` (`armature::runtime`), `ContinuousBatchScheduler` (`packed_deferred`), and `fitq_reader.cpp` (`armature::format`) while retaining all file I/O, `meta.signature`, `meta.weights_sha256`, `verify_source_files`, and payload SHA-256 verification.
    - `core/cache/{ssd_store,radix_tree}.cpp` intentionally retained in `magneto` to preserve 16 KiB-strided BLAKE3 checksum, striped multi-threaded tail `pread` (multi-100 MB snapshot TTFT), and `LeafRingSnapshotData` fields.
    - `tatooine` (`2x R9700`, `rocm10.2.0`): 0 warnings, **7/7 `ctest -L cpu` PASS** (`fleetq #20546`/`#20547`, `1.05 s`), **12/12 `ctest -L gpu` PASS** (`352.65 s`) + **live `magneto-serve` HTTP/Prometheus/chat smoke PASS** (`inkling2-exl3-2.5bpw.dynamo`, zero `vllm:spec_decode_*` leak with `--spec off`, `103.61 tok/s`, `radiance` restored UP & healthy, `fleetq #20549`).
  - **`engine-spec`** (`main`, pushed to `https://github.com/jkuepker/engine-spec.git`):
    - Added 5 per-model math contracts (`contracts/{inkling2,qwen4,muse_glimmer,deepseek_v41,nemochonk}.md`), 5 pure-Python-stdlib validation runners (`runners/{contract_check,t0_parity,kl21_gate,golden_compare,validate_matrix}.py`), and `tests/test_runners.py` (**18/18 unittest PASS**); updated `engine-parity.yaml` with Wave 3 SHAs & pins.

## Completed & Key Decisions
- Architecture blueprint: [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- **Cumulative net deduplication across all 3 engines (Waves 1–3):** `+4,560 / -45,240` (**~40,680 net LOC eliminated**) with 0 warnings, 0 GPU/Obj-C++/OS header leaks in `include/armature/`, and 0 homelab coupling.
- **Worktrees:** All temporary adoption worktrees (`.worktrees/{armature,format,wave3}-adopt`) removed across `stator`, `dynamo`, and `magneto`; all `third_party/armature` submodules cleanly registered at `3d71ff1`.

## Open Questions / Future Improvements
- **Optional `armature::SsdStore` striped-read & strided-checksum mode:** Adding optional 16 KiB-strided BLAKE3 + multi-threaded striped tail reads + opaque ring metadata fields to `armature::SsdStore` would let `magneto`'s remaining `core/cache/{ssd_store,radix_tree}.cpp` migrate without any multi-100 MB snapshot TTFT regression.
- **Note on SSD cache on-disk format:** Wave 3 switched `stator` and `dynamo` to `armature`'s flat `<dir>/<fp16>/<hash>.ips|.idt` layout (`armature-v1`); pre-existing `<fp>/{pages,tails}` cache directories can be safely pruned at convenience.
