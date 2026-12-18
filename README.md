# inkling2-mini-mtplx-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **`Inkling-2-Mini-MTPLX-Optimized-Quality`** with native **Block-8 DSpark** speculative decoding, **Zero-Extra-Pass Adaptive Multi-Branch Speculative Trees**, **Martingale Bayes-Optimal Verify Depth Pruning**, and **Batched Multi-Stream (`c2..c4`) DSpark**.

> **Headline Verified Results (Move 37 Round 3 Winner, 100% Lossless Speculative Decoding, 128/128 AR vs DSpark Exact Parity, 0.0 MB Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Auto-Detected `BR=2`, `pen=0.8ms`):** **126.7 tok/s** median `c1` (`T=0.0`, peak **185.5 tok/s**), **133.7 tok/s** median `c1` (`T=0.6`, peak **210.5 tok/s**), **158.2 tok/s** thinking mode, **249.9 tok/s** `c4` agg E2E (**330.0 tok/s** sum decode), **5,834 tok/s** 4K cold prefill, **5,951 tok/s** 16K cold prefill (**3/3 Needle PASS**, **105.4 ms** warm TTFT), **2.71 s** cold start, **19.12 GiB** peak RSS.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R3 Winner):** **114.7 tok/s** median `c1` (`T=0.0`, peak **142.3 tok/s** — **3.57x** `mtplx` AR / **+30.6%** over `mtplx` DSpark), **104.8 tok/s** `c1` (`T=0.6`), **135.8 tok/s** thinking mode, **184.9 tok/s** `c4` agg E2E (**261.1 tok/s** sum decode, **4/4** exact `c1` vs `c4` parity), **2,394 tok/s** 4K cold prefill (**6.44x** `mtplx 3.1.0` Control 0), **2,467 tok/s** 16K cold prefill (**3/3 Needle PASS**), **3.29 s** cold start (**4.13x** faster), **18.97 GiB** peak RSS (**-2.56 GiB** wired arena savings).

---

## 1. Target Hardware & Requirements

This engine targets Apple Silicon Macs with Metal 4.1 Neural Accelerator Extensions (MPP NAX):

- **Single Apple M5 Ultra Mac Studio (512 GiB unified memory, 80-core GPU, ~991 GB/s DRAM BW)** — automatically detects Apple Ultra and selects `INK_MAX_TREE_BR=2` + `INK_TREE_PENALTY_MS=0.8` so adaptive 2-branch trees win on both `T=0.0` and `T>0`.
- **Single Apple M5 Max MacBook Pro (128 GiB unified memory, 40-core GPU, ~494 GB/s DRAM BW)** — fits cleanly in **~19.0 GiB** peak RSS with 0.0 MB swap.
- **OS & Toolchain:** macOS 26.2+ / 27+, Xcode Command Line Tools (`clang++` with C++20, Metal 4.1 compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ `.venv`.

---

## 2. Intended Model Weights

This repository contains **engine code only** (no model weights). Download the MTPLX-Optimized-Quality checkpoint (which includes the embedded Block-8 DSpark drafter weights) from Hugging Face using the `hf` CLI:

| Role | Hugging Face Repository | Footprint |
| --- | --- | --- |
| **Target + Built-in DSpark Drafter** | [`Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality`](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality) | ~19 GiB runtime RSS (MTPLX hybrid NVFP4 + MXFP8 MoE + Looped Transformer + embedded DSpark Block-8) |

```bash
# Install Hugging Face CLI if needed: brew install huggingface-cli (or uv tool install huggingface_hub)
hf download Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality \
  --local-dir "$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"
```

---

## 3. What Changes Were Made & Metrics Optimized

Built from scratch in bare-metal Metal 4.1 (`metal/kernels_inkling2.metal`, `src/engine.hpp`) to outperform `mtplx 3.1.0 + mlx` across decode, prefill, concurrency, and cold start, then hill-climbed through **Move 37 Rounds 1, 2, and 3**:

### Key Engineering Breakthroughs
- **Move 37 Round 1 (Parallel Controllers & Martingale Bayes-Optimal Pruner):**
  - Replaced `mtplx` Python/MLX overhead with native Metal 4.1 kernels for the 48-visit looped transformer, NVFP4/MXFP8 MoE, and embedded Block-8 DSpark drafter (**5/5** top-5 parity, **128/128** AR vs DSpark match).
  - Parallelized controller mixing (`64-TG ctrl_down_b16` + `36*M-TG ctrl_mix_h`), fused loop preparation, and introduced **Unbiased Martingale / Wald's-identity Bayes-Optimal Verify Depth Pruning**.
- **Move 37 Round 2 (Zero-Spill Grouped MoE, Zero-`smQ` NAX Flash Banded-Sink Attention & Batched `c4` DSpark):**
  - Templated zero-spill grouped NVFP4 & MXFP8 MoE kernels with threadgroup `sm_ids` compaction (eliminating `mem_device` fences for `M≤32`).
  - **Batched Multi-Stream `c4` DSpark** (`VarSlotLayout`, batched conv/rollback/propose, batched Markov head, multi-stream marginal-cost concave Bayes `R*` allocator).
  - **Native BF16 Metal 4.1 NAX Flash Banded-Sink Attention** (`BQ=32, BK=64, D=128`) with head-major Q/R layout and **<16 KB zero-`smQ`** footprint (2x GPU occupancy, cutting local flash attention 183→106 ms and global 78→38 ms) + parallel-L FIR short-conv prefill (**6.44x** faster 4K prefill than `mtplx 3.1.0`).
- **Move 37 Round 3 (Exact Arena Hygiene, Half-NAX DSpark, Fused QKV-RoPE & Zero-Extra-Pass Multi-Branch Tree):**
  - **Exact `MetalArena` sizing hints** saved **2.56 GiB** of wired GPU slabs (peak RSS **18.97–19.12 GiB**, 0.0 MB swap).
  - **Native FP16 Half-NAX double-buffered DSpark kernels** (`ink_gemm_q4_nax_m16`, `bf16_nax_m16`, `nax_sk`) + **Fused DSpark Split-QKV + Q/K RMSNorm + RoPE + V copy** (deletes 5 dispatches + 5 barriers per propose, cutting `ns=4` propose by **15.0%**: 3.73→3.17 ms).
  - **Zero-Extra-Transformer-Pass Adaptive Multi-Branch DSpark Speculative Tree** (`BR ∈ {1..4}`, Top-4 step-0 Q8/Q4 Markov + templated shared-base `NS=2/3/4` parallel Markov rollout for only `+0.05 ms` propose overhead) with single-pass 4-wide fused CPU Leviathan-Chen `T>0` verification and auto-detected Apple Ultra `BR=2 / 0.8 ms` tuning.
  - Linear `tgid.x` unembed addressing (eliminating TLB thrash on the 922 MB unembed matrix) + `TG=128` 2-row/SG `B=1` NVFP4/MXFP8 MoE Down + deferred pipelined prefill observe.

### Before / After Verified Benchmark Table

| Metric | M5 Max Control 0 (`mtplx 3.1.0 + mlx`) | M5 Max Move 37 R3 (`inkling2-mini-mtplx-metal`) | M5 Ultra Move 37 R3 (`inkling2-mini-mtplx-metal`) |
| --- | ---: | ---: | ---: |
| **Cold Start** | 13.60 s | **3.29 s (4.13x faster)** | **2.71 s** |
| **Peak RSS / Swap Delta** | — | **18.97 GiB (-2.56 GiB wired) / 0.0 MB** | **19.12 GiB / 0.0 MB** |
| **`c1` `T=0.0` Median Decode** | 32.2 tok/s (AR) / 87.9 tok/s (DSpark) | **114.7 tok/s (3.57x AR / +30.6% DSpark)** | **126.7 tok/s** |
| **`c1` `T=0.0` Peak Decode** | 122.7 tok/s | **142.3 tok/s** | **185.5 tok/s** |
| **`c1` `T=0.6` Median / Peak Decode** | — | **104.8 / 138.9 tok/s** | **133.7 / 210.5 tok/s** |
| **Thinking Mode Decode** | — | **135.8 tok/s (PASS)** | **158.2 tok/s (PASS)** |
| **`c4` `T=0.0` Agg E2E / Sum Dec** | — | **184.9 / 261.1 tok/s (4/4 exact)** | **249.9 / 330.0 tok/s** |
| **`c4` `T=0.6` Agg E2E / Sum Dec** | — | **166.8 / 229.7 tok/s** | **238.9 / 353.3 tok/s** |
| **4K Cold Prefill (Needle)** | 371.7 tok/s | **2,394.4 tok/s (6.44x, PASS)** | **5,834.3 tok/s (PASS)** |
| **4K Warm TTFT** | — | **121.2 ms** | **148.1 ms** |
| **16K Cold Prefill (3/3 Needle)** | — | **2,466.6 tok/s (3/3)** | **5,951.2 tok/s (3/3)** |
| **16K Warm TTFT** | — | **135.7 ms** | **105.4 ms** |
| **AR vs DSpark Exact Parity** | — | **128/128** | **128/128** |
| **Anthropic `/v1/messages` (NS + SSE)** | — | **PASS** | **PASS** |

---

## 4. How We Did It & Skills Used

Every kernel, memory layout, and speculative algorithm was derived from first-principles roofline bounds, isolated A/B microbenchmarks, and live 8-stage HTTP qualification using two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Theoretical ceiling computation, Control 0 capture against `mtplx 3.1.0 + mlx`, disciplined A/B experiment ledger, and full-context qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Step-back architectural reframing that uncovered zero-`smQ` (<16 KB) NAX Flash Banded-Sink Attention, zero-extra-pass multi-branch DSpark trees, fused Split-QKV-RoPE, and Martingale Bayes verify-depth pruning.

---

## 5. Self-Contained Recreation Prompt

If you prefer not to run third-party code and want to recreate this bare-metal engine and optimization loop from scratch on your own Apple Silicon Mac, paste the prompt below into your coding agent:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MPP NAX) single-Mac inference engine and OpenAI/Anthropic HTTP server from scratch for `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` on macOS (Apple M5 Max / M5 Ultra).

Follow the `inference-optimisation-skill` (https://github.com/sybil-solutions/inference-optimisation-skill) and `move-37` (https://github.com/DannyMac180/skills/tree/main/move-37) methodology strictly:
1. Measure hardware DRAM bandwidth and FP16/BF16 GEMM TFLOPS first, then capture a Control 0 baseline against `mtplx 3.1.0 + mlx` (6 standard prompts at T=0.0, 4K prefill + Needle, and exact golden logit top-5 parity).
2. Implement a direct safetensors loader + exact-sized wired `MetalArena` (~19 GiB total RSS, 0 MB swap) supporting the 48-visit looped transformer, short causal convolutions, banded-sink attention, hybrid NVFP4 + MXFP8 MoE, and embedded Block-8 DSpark drafter.
3. Implement Metal 4.1 kernels (`kernels_inkling2.metal`):
   - Zero-spill templated BF16 GEMV (`M=1..8`), Unpack-Once zero-spill NVFP4 & MXFP8 Grouped MoE (`CNT=1..8`), and `TG=128` 2-row/SG `B=1` MoE Down.
   - Head-major zero-`smQ` (<16 KB) Metal 4.1 NAX Flash Banded-Sink Attention (`BQ=32, BK=64, D=128`) and parallel-L FIR short-conv prefill.
   - Double-buffered native FP16 Half-NAX DSpark kernels, fused Split-QKV + Q/K RMSNorm + RoPE + V copy, linear `tgid.x` unembed addressing, and deferred pipelined prefill `dspark_observe`.
   - Zero-extra-pass adaptive multi-branch DSpark speculative tree (`BR in {1..4}`, auto-selecting `BR=2` + `0.8 ms` MoE penalty on Apple Ultra), Martingale Bayes-optimal verify-depth pruner, single-pass 4-wide fused CPU Leviathan-Chen `T>0` verifier, and batched multi-stream `c4` DSpark.
4. Expose a `ctypes` C API wrapped by FastAPI/Uvicorn (`server.py`) supporting OpenAI `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages` (streaming & non-streaming, thinking blocks), `/health`, and `/stats`.
5. Run noise-controlled A/B experiments logged to a JSONL ledger and qualify the final winner on a live 8-stage HTTP gate (128/128 AR vs DSpark parity, 4/4 c1 vs c4 parity, 3/3 16K Needle, thinking mode, Anthropic parity, 0 MB swap).
```

---

## 6. Build, CLI Flags, Environment Variables & Usage

### Build & Isolated Python Setup (`uv`)

```bash
# 1. Build libinkling2_mini_metal.dylib and inkling2-mini-test
make -j8

# 2. Create an isolated Python environment with uv
uv venv .venv
uv pip install -e .
```

### Start, Stop & Check Status

```bash
# Background daemon (default port 8120)
./start.sh start \
  --model-dir "$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality" \
  --port 8120

# Foreground run
./start.sh run --port 8120

# Health / Stop / Restart
./start.sh status
./start.sh stop
./start.sh restart
```

### CLI Flags (`start.sh` & `server.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | HTTP bind host |
| `--port` | `8120` | HTTP bind port |
| `--model-dir` | `$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` | Target weights directory |
| `--model-id` | `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` | Served OpenAI/Anthropic model ID |
| `--draft-k` | `7` | DSpark speculative draft horizon `K` (`1..7`) |
| `--no-dspark` | off | Disable DSpark speculative decoding (pure AR) |
| `--bf16-head` | off | Keep DSpark draft head in BF16 instead of Q4 |
| `--no-bayes-pruner` | off | Disable Bayes-optimal verify-depth pruning |
| `--q4-markov` | off | Use Q4 Markov head instead of exact Q8 Markov head |
| `--max-tree-br` (`server.py`) | Auto (`2` Ultra) | Override `INK_MAX_TREE_BR` tree branching factor (`0..4`) |
| `--max-tree-b` (`server.py`) | engine default | Override `INK_MAX_TREE_B` max tree verify nodes (`8..16`) |
| `--c4-max-m` (`server.py`) | `16` | Override `INK_C4_MAX_M` concurrent verify batch cap (`8..32`) |
| `--tree-penalty-ms` (`server.py`) | Auto (`0.8` Ultra) | Override `INK_TREE_PENALTY_MS` MoE extra-expert penalty (ms) |

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` / `INK2_MODEL_DIR` | `$HOME/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` | Target weights path |
| `HOST` / `INK2_HOST` | `0.0.0.0` | Bind host |
| `PORT` / `INK2_PORT` | `8120` | Bind port |
| `MODEL_ID` / `INK2_MODEL_ID` | `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` | Served model ID |
| `DRAFT_K` / `INK2_DRAFT_K` | `7` | DSpark draft horizon `K` |
| `PYTHON_BIN` / `INK2_PYTHON` | `.venv/bin/python` | Python interpreter path |
| `INK_MAX_TREE_BR` | Auto (`2` on Ultra) | Adaptive speculative tree branching factor (`0..4`) |
| `INK_MAX_TREE_B` | engine default | Max speculative tree verify nodes (`8..16`) |
| `INK_C4_MAX_M` | `16` | Max batched verify tokens across concurrent streams (`8..32`) |
| `INK_TREE_PENALTY_MS` | Auto (`0.8` on Ultra) | MoE extra-expert penalty (ms) in Bayes tree DP |

### API Examples

**OpenAI Chat Completions (Streaming):**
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

**Anthropic Messages API:**
```bash
curl -s http://127.0.0.1:8120/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Explain virtual memory and TLBs briefly."}]
  }'
```

---

## License

MIT License — see [LICENSE](LICENSE).
