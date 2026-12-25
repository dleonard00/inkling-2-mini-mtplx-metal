# inkling-2-mini-mtplx-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++20 and Apple Metal 4.1 inference engine and native HTTP server for **`Inkling-2-Mini-MTPLX-Optimized-Quality`**, built for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the MTPLX hybrid 4-bit floating-point (`NVFP4`) and 8-bit microscaling (`MXFP8`) Mixture-of-Experts looped transformer with lossless **DFlash2** or built-in **DSpark** speculative decoding, **full native 1,048,576 (1M) elastic context**, **Inkling-2 multi-image vision (`image_url`)** via a lazy persistent MLX sidecar (`mm_sidecar/`), and MTPLX 3.1.0 neutral-default fast-path compatibility.

## Performance at a Glance

![Inkling-2-Mini MTPLX Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server on a single Apple M5 Ultra Mac Studio (512 GB unified memory) with **0.00 MB swap**:

### 1M Context & Vision Upgrade A/B (Baseline `32K` vs Upgraded `1,048,576`)

| Workload | Baseline (`32K`, Text-Only) | Upgraded (`1M` + Vision) | Retention / Result |
| --- | ---: | ---: | ---: |
| **Single-User Decode (`c1`, T=0.0 / T=0.6)** | 221.2 / 156.4 tok/s | **224.2 / 156.8 tok/s** | **101.4% / 100.2%** (bit-exact DFlash2 & AR) |
| **Single-User Decode Post-Vision Sidecar (`c1`, T=0.0)** | 221.2 tok/s | **222.8 tok/s** | **100.7%** (0 decode-loop changes) |
| **Concurrent Decode (`c4` / `c8` / `c16` / `c64`)** | 316.8 / 533.8 / 984.7 / 2,181.3 tok/s | **319.7 / 574.4 / 970.2 / 2,214.1 tok/s** | **98.5% – 107.6%** (64/64 pass) |
| **Prefill (4K / 16K Cold & Exact Repeat)** | 7,586 / 7,469 tok/s (0.35 / 0.39 ms) | **7,615 / 7,490 tok/s (0.34 / 0.43 ms)** | **100.4% / 100.3%** (cold needle PASS) |
| **Cold RSS (Text-Only Main / Full Tree)** | 18.38 / 21.32 GiB | **18.38 / 21.33 GiB** | **+0.00 GiB** (`0 ms` sidecar boot overhead) |
| **Peak Memory @ 980K Context + Vision Sidecar** | *(32K cap)* | **18.72 GiB RSS / 115.4 GiB tree `phys_footprint`** | **0.00 MB swap** (flat 64K–1M footprint) |
| **Long-Context Needle Recall (`62K` / `258K` / `518K` / `980,047` tok)** | *(32K cap)* | **6,205 / 3,534 / 2,215 / 1,323 tok/s pf**<br>**96.3 / 49.2 / 28.0 / 19.6 tok/s dec** | **4/4 exact PASS** (73 SSE keepalives @ 980K) |
| **Multi-Image Vision (1–10 Images + Anthropic)** | *(text-only)* | **10/10 exact 10-image + real photos** | **PASS** (OpenAI + Anthropic NS/SSE + DFlash2) |

*(On the broader multi-prompt throughput suite: `179.9` median / `263.7` peak c1 T=0, `384.4` tok/s verbatim file-editing with escalating K=127 prompt lookup, and up to `3,014.8` combined tok/s across 64 concurrent users.)*

## What This Engine Accomplishes

- **Full Native 1M (`1,048,576`) Elastic Context with Zero Swap:** Expands the 64-slot contiguous elastic global KV pool to native 1M (`unit_global_ctx=16,384`, 8 global visits out of 48 total looped visits = only `32 KiB/token` BF16 KV), passing **4/4 exact Needle-in-a-Haystack** tests at `62K`, `258K`, `518K`, and `980,047` tokens (**1,323 tok/s** prefill, **19.6 tok/s** decode) with **+0.00 GiB** cold RSS overhead (`18.38 GiB` main RSS, `115.4 GiB` flat peak full-tree `phys_footprint`) and **0.00 MB swap**.
- **Inkling-2 Multi-Image Vision with Zero Text-Only Overhead:** Integrates a standalone, vendored lazy MLX multimodal sidecar (`mm_sidecar/`, C++20 client in `include/mm_sidecar_client.hpp`) that spawns only on the first multimodal request (**0 ms boot** and **0 GiB cold RSS** overhead for text-only traffic). Loads only the 23-layer ViT vision tower (~0.7s, ~1.0 GiB RSS), scatters BF16 vision embeddings post-`embed_norm` inside the Metal prefill pass, bypasses text-only prefix KV caches for visual isolation, and keeps DFlash2 speculative decoding active after multimodal prefill.
- **Zero Short-Context Regression & Exact Parity:** Retains **101.4%** c1 T=0 decode (`224.2 tok/s`, bit-exact parity across both DFlash2 and pure autoregressive `--no-dspark`), **100.7%** post-sidecar decode (`222.8 tok/s`), **98.5%–107.6%** concurrent throughput up to `c64` (`2,214 tok/s`), and **100.3%–100.4%** 4K/16K prefill with sub-millisecond (`0.34–0.43 ms`) exact-repeat latency.
- **Production OpenAI & Anthropic APIs:** Native zero-Python-hot-loop C++20 HTTP/1.1 + SSE server supporting `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` (streaming & non-streaming), structured tool calling (NS + SSE), 4-level `reasoning_effort` (`none`/`low`/`medium`/`high`), 256 MiB request body cap, 10-second SSE keepalives during long prefills, and clean HTTP 400 `context_length_exceeded` guards.

## Key Engineering Highlights

- **64-Bit Elastic KV Indexing & Exact Q0.64 Drafter RoPE:** All 5 C++/Metal KV parameter structs use 8-byte-aligned `uint64_t` offsets verified by `static_assert(offsetof(...))`, split-KV decode scales up to 64 splits for 80-core saturation from 64K–1M while staying identical below 8K, and DFlash2/DSpark RoPE uses 64-bit Q0.64 phase tables (`< 2e-8` phase error at position `1,048,576`).
- **Direct-Gather Matrix-Accelerated MoE & Single-Chunk 4K Prefill:** Compact 8.5 KB threadgroup kernels gather activations directly into Apple M5 matrix registers across all 48 looped visits (-48 barriers/pass), while 16 KB 4-SG `BK=128` NAX FlashPrefill and an 80-core parallel router sustain **7,490–7,615 tok/s** on 4K–16K prompts.
- **Zero-Extra-RSS Vision Scatter & Memory-Safe Chunked Tokenization:** Multimodal prefill scatters `mm_embeds_bf16` via `ink_scatter_embeds` reusing idle scratch buffers (+0 MiB extra GPU allocation), while `tokenizer_helper.py` uses bit-exact 32 KiB boundary-aware chunked encoding with byte-bounded LRU caches to keep worker RSS flat across repeated 1M prompts.
- **Parallel Tokenization, Deferred Exact-Repeat Cache & General-Parent Speculative Trees:** An 8-worker parallel tokenizer pool, deferred post-first-token exact-repeat cache, escalating K=127 prompt-lookup decoding, and mathematically exact keyed Gumbel-Max stochastic coupling keep both deterministic and creative generation 100% lossless.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **62.1%** raw overall → **65.9%** nuanced adjusted overall (**+3.9 pts** after spirit-of-the-test formatting audit; 22 `answer_in_thinking` items on `ARC-AGI`/`AMC/AIME`).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `AMC/AIME` **80.0%**, `GSM8K` **80.0%**, `MedXpertQA` **70.0%** (`SEAL-Tools` 57.5%).
- **Capabilities Verified Live:** Structured OpenAI `tool_calls` (NS + SSE), 4-level `reasoning_effort`, `/v1/completions` (NS + SSE), Anthropic `/v1/messages` (text + vision, NS + SSE), and 10/10 multi-image visual grounding.

## Development Methodology

This engine was built and tuned using two open-source AI coding-agent skills:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Computes hardware bandwidth and compute ceilings upfront, captures honest baselines and bit-exact parity references, and gates every change with noise-controlled A/B experiments.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Encourages structural breakthroughs once incremental tuning plateaus — including the elastic 64-slot 1M KV pool, direct-gather MoE kernels, single-pass inline prefix checkpointing, GPU-deferred convolution rollbacks, and the zero-overhead lazy vision sidecar.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 991 GB/s memory bandwidth)**. *(Automatically scales default context to 256K on 96–255 GB Macs and 64K below 96 GB; override anytime via `--max-ctx 4096..1048576`.)*
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (C++20 and Metal 4.1 compiler), and [`uv`](https://docs.astral.sh/uv/) for isolated Python environments.

### Download Weights

This repository contains engine code only. Download the MTPLX-Optimized-Quality weights (includes built-in DSpark drafter and all 422 `model.visual.*` vision weights), plus optionally the 4-bit DFlash2 drafter:

```bash
# 1. Target model + vision tower + built-in DSpark drafter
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
# 1. Build the standalone native engine, HTTP server, Metal library, shared library, and test binary
make -j8

# 2. Create the isolated Python environment for tokenization
uv venv .venv
uv pip install -e .

# 3. Optional (for image_url / multi-image vision support): sync the vendored MLX vision sidecar
(cd mm_sidecar && uv sync)

# 4. Start the server (defaults to native 1,048,576 context on 256 GB+ Macs; port 8120)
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

**OpenAI Chat Completions (`/v1/chat/completions`, text or `image_url`):**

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

**Anthropic Messages (`/v1/messages`, text or base64 `image`):**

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
- **`dleonard00` Sibling Bare-Metal Metal 4.1 Engines ([`inkling-2-mini-metal`](https://github.com/dleonard00/inkling-2-mini-metal), [`nemochonk-metal`](https://github.com/dleonard00/nemochonk-metal), [`qwen4-metal`](https://github.com/dleonard00/qwen4-metal), [`mimo-flash-metal`](https://github.com/dleonard00/mimo-flash-metal), [`inkling-2-small-metal`](https://github.com/dleonard00/inkling-2-small-metal)):** Cross-pollinated direct-gather Mixture-of-Experts, compact FlashPrefill, GPU-deferred convolution rollback, shared-memory verification attention, parallel tokenizer pools, deferred repeat caching, and vendored multimodal sidecar integration.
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
