# armature

**Shared pure-C++20 CPU serving runtime, tokenizers, schedulers, prefix cache, and OpenAI/Prometheus contract layer for native GPU inference engines.**

Built as the common structural core underneath [`magneto`](https://github.com/jkuepker/magneto) (AMD ROCm/HIP), [`dynamo`](https://github.com/jkuepker/dynamo) (Apple Silicon Metal 4), [`stator`](https://github.com/jkuepker/stator) (NVIDIA Blackwell CUDA/RoCEv2), and any third-party GPU backend.

## What Armature Provides

Implement **one** coarse C++20 interface (`armature::Engine`) for your GPU backend and immediately get:

- **OpenAI HTTP/1.1 + Zero-Buffering SSE Server (`armature_server`):** `/v1/chat/completions`, `/v1/completions` (including `prompt_logprobs`), `/v1/models`, `/slots`, `/server_info`, `/health`, and parameterized `vllm:*` + `<engine>_*` Prometheus `/metrics`.
- **Native Tokenizers, Chat Templates, Parsers & Grammar (`armature_tokenizer`):** HF BPE + tiktoken loaders, Unicode pretokenizers, multi-model chat templates, reasoning & tool-call stream parsers, and constrained JSON-Schema grammar masks (`inkling2`, `qwen4`, `deepseek_v41`, `muse_glimmer`, `nemochonk`, plus string-keyed registration for custom models).
- **Logical Prefix Cache, Scheduler & Speculative Helpers (`armature_cache`):** `RadixTree`, continuous-batching `Scheduler`, `SuffixAutomaton`, `AdaptiveSpecState`, BLAKE3 hashing, and cross-platform direct-I/O `SsdStore` (`F_NOCACHE` on macOS, `O_DIRECT` on Linux).
- **Multi-Replica Routing (`armature_runtime`):** String-keyed `ModelRegistry` and prefix-sticky `DpRouterEngine` for `DP=N` multi-GPU scaling.
- **Zero GPU Coupling:** Zero CUDA/HIP/Metal headers, zero physical VRAM/UMA assumptions, and only three C++ dependencies (`simdjson`, `llhttp`, `fmt`).

## Build & Test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DARMATURE_WERROR=ON
cmake --build build -j
(cd build && ctest --output-on-failure)
```

## Building a New GPU Backend

See [`examples/starter_engine/`](examples/starter_engine/) for a minimal standalone `armature::Engine` implementation that links `armature::core` and serves the full OpenAI + Prometheus contract.
