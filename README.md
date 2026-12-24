# inkling-2-mini-mtplx-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++ and Apple Metal 4.1 (Apple's low-level GPU programming interface) inference engine and native HTTP server for **`Inkling-2-Mini-MTPLX-Optimized-Quality`**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the MTPLX hybrid 4-bit floating-point (`NVFP4`) and 8-bit microscaling (`MXFP8`) Mixture-of-Experts looped transformer with lossless **DFlash2** (a lightweight block-diffusion draft model) or built-in **DSpark** speculative decoding, full **128K multi-turn context caching**, and MTPLX 3.1.0 neutral-default fast-path compatibility.

## Performance at a Glance

![Inkling-2-Mini MTPLX Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server on a single Apple M5 Ultra Mac Studio (512 GB unified memory) with zero swap usage:

| Workload | Earlier Engine (32-Slot) | `inkling-2-mini-mtplx-metal` (64-Slot) | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (temperature 0.0)** | 167.6 med / 212.4 peak | **179.9 median / 263.7 peak tokens/s** | **+24% peak speed** |
| **Single-User Speed (temperature 0.6) / Thinking** | n/a *(not measured in prior release)* / 217.2 tokens/s | **152.4 med (225.5 peak) / 208.3 tokens/s** | **Lossless exact parity** |
| **Code & Verbatim File Editing** | 264.4 tokens/s | **384.4 tokens/s** | **+45% faster (100% exact)** |
| **16 Simultaneous Users (temperature 0.0)** | 671.9 end-to-end / 954.6 combined | **779.5 end-to-end / 1,175.5 combined tokens/s** | **+23% combined; -17% latency** |
| **32 Simultaneous Users (temperature 0.0)** | 969.0 end-to-end / 1,436.5 combined | **1,252.2 end-to-end / 1,986.0 combined tokens/s** | **+38% combined throughput** |
| **64 Simultaneous Users (temperature 0.0 / 0.6)** | *(32-slot maximum)* | **1,869.0 / 1,668.6 end-to-end (3,014.8 / 2,677.2 combined)** | **2.1x higher peak throughput** |
| **Long-Prompt Reading (4K / 8K / 16K Cold)** | 6,034.5 / 6,330.1 / 6,253.5 tokens/s | **7,578.8 / 7,655.7 / 7,437.3 tokens/s** | **+19% to +26% faster; 3/3 16K recall** |
| **Exact Repeat Prompt Latency (4K / 16K)** | 83.1 ms / 72.3 ms | **1.1 ms / 1.2–1.5 ms** | **75x / 60x faster** |
| **Cold Start / Peak Memory Usage** | 3.02 s / 19.07 GB | **1.65 s / 19.08 GB (0 MB swap)** | **1.8x faster start; 2x user slots** |

## What This Engine Accomplishes

- **3,000+ Combined Tokens/s at 19 GB Memory:** Serves up to **64 simultaneous users** at **1,869.0 tokens/s** end-to-end (**3,014.8 tokens/s** combined decode) in just **19.08 GB** of unified memory with **0 MB swap**, **zero GPU errors**, and a **1.65-second** cold start (including runtime Metal 4.1 compilation with zero Xcode required).
- **Fast Single-User & Verbatim Editing Performance:** Delivers **179.9 tokens/s** median (**263.7 tokens/s** peak) for a single user and **384.4 tokens/s** on verbatim file edits while maintaining bit-exact parity with standard autoregressive generation.
- **Sub-2 ms Repeat Prompts & Full 128K Multi-Turn Support:** Answers repeated 4K and 16K prompts in **1.1–1.5 ms**, processes cold 4K–16K prompts at **7,437–7,656 tokens/s** (passing 3/3 cold 16K Needle-in-a-Haystack tests), and supports up to **128K context** (`--max-ctx 131072`) with incremental multi-turn prefix caching.
- **Native OpenAI, Anthropic & MTPLX 3.1.0 Compatibility:** Runs a zero-Python-hot-loop C++ HTTP server supporting OpenAI (`/v1/chat/completions`, `/v1/completions`), Anthropic (`/v1/messages`) streaming and non-streaming responses, and MTPLX 3.1.0 neutral-default sampling parameters on the fast batched GPU path.

## How We Achieved These Improvements

- **Direct-Gather Matrix-Accelerated Mixture-of-Experts & Single-Chunk 4K Prefill:** Compact 8.5 KB threadgroup kernels gather activations directly into Apple M5 matrix registers across all 48 looped transformer visits, removing 48 GPU synchronization barriers per pass. Expanding the single-chunk buffer window lets full 4K chat prompts process in one collision-free pass at **7,578.8 tokens/s** (**8,210.5 tokens/s** raw).
- **Exact-Occupancy FlashPrefill & 80-Core Parallel Routing:** A 16 KB FlashPrefill attention kernel halves inner loop iterations across all 48 visits, while zero-spill 16-bit matrix kernels, full 80-core parallel controller projections, and a 4.5x faster parallel router eliminate GPU core starvation across both prefill and 64-user verification.
- **Elastic 64-Slot Contiguous Memory Pool & GPU-Side Rollback:** Slicing the global conversation memory cache into a contiguous elastic pool doubles maximum concurrency to 64 slots while cutting virtual overhead in half. Moving 48-visit convolution state rollbacks onto the GPU overlapped with embedding normalization removes CPU copy stalls during high-concurrency bursts.
- **Parallel Tokenization, Deferred Exact-Repeat Cache & Escalating Prompt Lookup:** An 8-worker thread-safe parallel tokenizer pool with two-level paragraph prefix caching cuts multi-user startup latency by **15%–20%** with zero single-user penalty. A deferred post-first-token exact-repeat cache drops 4K/16K repeat latency to **1.1–1.5 ms**, and escalating prompt-lookup decoding verifies up to 127 matching tokens in one step.
- **General-Parent Speculative Trees & Exact Stochastic Coupling:** Supports calibrated arbitrary-branch speculative trees for DFlash2 and DSpark alongside mathematically exact keyed Gumbel-Max stochastic sampling so both deterministic and creative outputs stay 100% lossless.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **62.1%** raw overall → **65.9%** nuanced adjusted overall (**+3.9 pts** after spirit-of-the-test formatting audit; 22 `answer_in_thinking` items on `ARC-AGI`/`AMC/AIME`).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `AMC/AIME` **80.0%**, `GSM8K` **80.0%**, `MedXpertQA` **70.0%** (`SEAL-Tools` 57.5%).
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills** — reusable Markdown playbooks that guide an AI coding assistant through a structured engineering process rather than ad-hoc trial and error. We used two open-source skills:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Computes hardware memory-bandwidth and compute ceilings upfront, captures honest baselines and exact parity references, gates every optimization with noise-controlled A/B experiments, and runs end-to-end live HTTP qualification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Prompts the workflow to step back once incremental improvements level off, question baked-in assumptions, and uncover structural wins — including the elastic contiguous 64-slot memory pool, direct-gather Mixture-of-Experts kernels, single-pass inline prefix checkpointing, and GPU-deferred convolution rollbacks.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 991 GB/s memory bandwidth)**.
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (C++20 and Metal 4.1 runtime compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ environment.

### Download Weights

This repository contains engine code only. Download the MTPLX-Optimized-Quality weights (which include the built-in DSpark drafter), plus optionally the 4-bit DFlash2 drafter (auto-detected if placed in `<model_dir>/dflash2` or passed via `--dflash2-dir`):

```bash
# 1. Target model + built-in DSpark drafter
hf download Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality \
  --local-dir "$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"

# 2. Optional: 4-bit DFlash2 drafter + 32K vocabulary shortlist
hf download grant-ai/Inkling-2-Mini-EXL3-Liberated \
  --include "dflash2/*" \
  --local-dir "$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"
```

*(Base DFlash2 checkpoint: [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2).)*

### Build & Run

```bash
# 1. Build the native engine, HTTP server, shared library, and test binary
make -j8

# 2. Create an isolated Python environment with uv
uv venv .venv
uv pip install -e .

# 3. Start the background server (default port 8120; pass --max-ctx 131072 for 128K mode)
./start.sh start \
  --model-dir "$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality" \
  --port 8120

# Foreground run / Health / Stop / Restart
./start.sh run --port 8120
./start.sh status
./start.sh stop
./start.sh restart
```

### Quick API Test

**OpenAI Chat Completions (`/v1/chat/completions`):**

```bash
curl -s http://127.0.0.1:8120/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
    "messages": [{"role": "user", "content": "Solve 0/1 knapsack with DP."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

**Anthropic Messages (`/v1/messages`):**

```bash
curl -s http://127.0.0.1:8120/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Explain virtual memory and TLBs briefly."}]
  }'
```

## Credits & Acknowledgements

This engine builds directly on open weights, research, and engineering shared by the Apple Silicon and local-AI community:

- **`@LazyLocalLLM`, `@u1tra_instinct`, and `@ashxhart`:** Bank-conflict-free padded matrix tiling and software-pipelined weight prefetching inspiring our prefill and direct-gather Mixture-of-Experts and DFlash2 kernels.
- **`dleonard00` Sibling Bare-Metal Metal 4.1 Engines ([`inkling-2-mini-metal`](https://github.com/dleonard00/inkling-2-mini-metal), [`nemochonk-metal`](https://github.com/dleonard00/nemochonk-metal), [`qwen4-metal`](https://github.com/dleonard00/qwen4-metal), [`mimo-flash-metal`](https://github.com/dleonard00/mimo-flash-metal), [`inkling-2-small-metal`](https://github.com/dleonard00/inkling-2-small-metal)):** Cross-pollinated direct-gather Mixture-of-Experts, compact FlashPrefill, GPU-deferred convolution rollback, shared-memory verification attention, parallel tokenizer pools, and deferred repeat caching.
- **Apoorv Saxena (`@apoorvumang`, [`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)):** Prompt-lookup n-gram suffix matching behind our escalating verbatim-edit acceleration.
- **`@haxlys_JH` & `@youssofal` (MTPLX `v3.1.0` — [X post 1](https://x.com/haxlys_JH/status/2133843474118222162), [X post 2](https://x.com/haxlys_JH/status/2133843871994159576), [`youssofal/MTPLX` v3.1.0](https://github.com/youssofal/MTPLX/releases/tag/v3.1.0), [Hugging Face checkpoint](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality)):** Target hybrid checkpoint, native Metal batch replay concurrency design, and neutral-default sampling fast-path recognition.
- **`@CerebralCoding_`, `@ddalcu`, and `@ivanfioravanti` ([`@CerebralCoding_` X post 1](https://x.com/CerebralCoding_/status/2126230441187213370), [X post 2](https://x.com/CerebralCoding_/status/2126230673660723439), [`@ddalcu` X post](https://x.com/ddalcu/status/2126119551980949820), [`github.com/CerebralCoding`](https://github.com/CerebralCoding), [`ddalcu/mlx-serve v26.11.4`](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.4), [PR #1331](https://github.com/ddalcu/mlx-serve/pull/1331)):** Apple Silicon DFlash2 speculative tree benchmarks, grouped Mixture-of-Experts tuning, and far-past attention optimization.
- **`@VTX_727` ([X post](https://x.com/VTX_727/status/2129959061118468563)):** Metal barrier-wave elimination insights for Inkling-2-Mini's 48-visit looped transformer.
- **`@grantoverton` (TensorFold / `grant-ai` — [X post](https://x.com/grantoverton/status/2127855259871740181), [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr), [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated)):** 4-bit DFlash2 drafter weights, 32K vocabulary shortlist, and open-source reference designs for general-parent speculative trees and keyed Gumbel-Max stochastic coupling.
- **`incoai` ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)):** Base 5-layer Block-8 DFlash2 speculative drafter checkpoint.
- **`@bleugreen` & `@jundot` ([`oMLX` PR #6203](https://github.com/jundot/omlx/pull/6203), [PR #6059](https://github.com/jundot/omlx/pull/6059)):** Zero-extra-memory GPU batched Top-K verification and shared-cost multi-stream speculative depth budgeting.
- **Tri Dao (`@tri_dao`, [FlashAttention-2, arXiv:2307.08691](https://arxiv.org/abs/2307.08691), [`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention)):** Online-softmax tiled attention algorithm underlying our FlashPrefill kernels.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) & Charlie Chen et al. ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318)):** Mathematically lossless speculative decoding and rejection sampling.
- **Optimization Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
