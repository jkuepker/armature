# `armature` — Working State

**Updated:** 2026-12-20 (Wave 2 `/hybrid-swarm` COMPLETE: `armature_format` adopted & hardware-verified across `stator`, `dynamo`, and `magneto`; `engine-spec/engine-parity.yaml` updated & signed off)

## Current Focus
- **All 5 repos are clean, cross-model signed off, and verified on `main`:**
  - **`armature`** (`main`, pushed to `origin/main`; engine submodule pin `b2a34a5`): Phases 0 + Core Hardening + Phase 4 (`armature_format` + CMake packaging) verified **7/7 `ctest` PASS, 0 warnings** on macOS AppleClang 21 (`endor`, `fleetq #20454`) and Linux GCC 13.3.0 (`spark2`, `fleetq #20455`), plus `cmake --install` + `find_package(Armature)` consumer (`fleetq #20438`).
  - **Phase 1 + Format — `stator`** (`main` @ `a4697c7`, `third_party/armature` @ `b2a34a5`):
    - Core adoption (`1591b7b`): `+587 / -14,573` (~14.0K net LOC removed), live `stator-serve` HTTP/Prometheus/chat smoke (`fleetq #20488`, `earlyoom: active`, 67 GB avail, zero `vllm:spec_decode_*` leak, `enable_thinking=false` -> `"4"`).
    - `armature_format` adoption (`a4697c7`, `+81 / -254`, 6 files): deduplicated `STATOR01`/`DYNAMO01` v1+v2 header/descriptor structs & `decode_bundle_header`. Verified 0 host/nvcc warnings (`-DSTATOR_WERROR=ON`, CUDA 13.0.88 `sm_121a`, GCC 13.3.0), **62/63 passed, 0 failed, 1 expected `--gpu` skip** on `spark1` (`fleetq #20513`, `195.93 s`, `earlyoom: active`, 83 GB avail) and synced/rebuilt cleanly in `spark1:~/code/stator/build` (`fleetq #20514` + `#20519` rerun of transient `prop_qwen4_tp2` loopback timeout PASS in `7.80 s`).
  - **Phase 2 + Format — `dynamo`** (`main` @ `24abe9d`, `third_party/armature` @ `b2a34a5`):
    - Core adoption (`e33b695`): `+609 / -12,458` (~11.8K net LOC removed), `QWEN4_GOLDEN_DUMP_IDENTICAL_0BIT` (`fleetq #20468`), live `dynamo-serve` smoke (`fleetq #20452`).
    - `armature_format` adoption (`24abe9d`, `+229 / -1,156`, 8 files): deduplicated `DYNAMO01`/`STATOR01` bundle headers, `DynamoQMeta`/`FitqMeta`, and `FITQ` container header parsing while preserving `meta.signature`, `meta.weights_sha256`, and payload SHA-256 verification. Verified 0 warnings (`-DDYNAMO_WERROR=ON`, AppleClang 21), **30/30 `ctest` PASS** on `endor` (`fleetq #20518`, `629.52 s`).
  - **Phase 3 + Format — `magneto`** (`main` @ `8b9afb8`, `third_party/armature` @ `b2a34a5`):
    - Core adoption (`a7077d3`): `+1,250 / -10,175` (~8.9K net LOC removed), 12/12 `ctest -L gpu` PASS (`fleetq #20483`, `radiance` restored UP & healthy).
    - `armature_format` adoption (`8b9afb8`, `+47 / -197`, 3 files): deduplicated `safetensors` prefix/header JSON parsing & dtype tables; `FITQ` reader intentionally retained in `magneto` (see Open Questions below). Verified 0 warnings, **7/7 `ctest -L cpu` PASS** on `tatooine` (`fleetq #20509`/`#20510`, `1.06 s`) and synced/rebuilt in `tatooine:/data/src/magneto/build` (`fleetq #20515`/`#20516`, `7/7` PASS in `1.08 s`).
  - **`engine-spec`** (`main` @ `fc1e7bf`, local — not pushed): added backward-compatible `shared_runtimes:` (`armature`) + per-engine `armature:` tracking blocks (`adopted_modules: ["headers", "platform", "tokenizer", "cache", "server", "format"]`), flipped `api_surface[enable_thinking=false].cells.stator` to `pass` (`fleetq #20488`), validated with Ruby + Python `YAML.safe_load`.

## Completed & Key Decisions
- Architecture blueprint: [docs/plans/2026-12-19-armature-architecture.md](docs/plans/2026-12-19-armature-architecture.md) (`unanimis` `21411a00-45c9-4e27-ac7a-91b39fa63274`).
- **Cumulative net deduplication across all 3 engines (Waves 1 + 2):** `+2,803 / -38,813` (**~36,010 net LOC eliminated**) with 0 warnings, 0 GPU/Obj-C++/OS header leaks in `include/armature/`, and 0 homelab coupling.
- **Worktrees:** All temporary adoption worktrees (`.worktrees/armature-adopt` and `.worktrees/format-adopt`) removed across `stator`, `dynamo`, and `magneto`; all `third_party/armature` submodules cleanly registered at `b2a34a5`.

## Open Questions / Blockers
- **Remote pushes held for user OK:** Only `/opt/code/armature` `main` has been pushed to `origin/main`. Local `main` commits in `stator` (`a4697c7`), `dynamo` (`24abe9d`), `magneto` (`8b9afb8`), and `engine-spec` (`fc1e7bf`) are ready to push when approved.
- **Future `armature_format` extensions discovered during Wave 2 adoption (non-blocking):**
  1. `family_from_wire_id(uint16_t)` in `include/armature/format.hpp` currently uses stator wire IDs (`3 = deepseek_v41`, `4 = muse_glimmer`), whereas `DYNAMO01` bundles use `3 = MuseGlimmer` (harmless today because `dynamo` decodes `family_wire` directly; consider making `family_from_wire_id(BundleFlavor, uint16_t)` flavor-aware).
  2. Full `magneto` `fitq_reader.cpp` deduplication requires extending `armature_format` with `FitqRecordKind::PackedRow` (P31 format), `effort`/`centre`/`L`/`kS`/`V` record fields, raw JSON byte spans for `weights_sha256` & `signature` verification, and optional nested-object duplicate-key checks (`meta.model`).

## Next Steps
1. Push local `main` branches in `stator`, `dynamo`, `magneto`, and `engine-spec` when ready.
2. Optionally implement the two `armature_format` follow-up extensions (flavor-aware `family_from_wire_id` + `PackedRow`/raw-JSON-span FITQ support for `magneto`).
