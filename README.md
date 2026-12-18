# inkling2-mini-mtplx-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **`Inkling-2-Mini-MTPLX-Optimized-Quality`** with native **NVFP4 DFlash2** (plus embedded **Block-8 DSpark** fallback), **General-Parent Calibrated Speculative Trees**, **Keyed SplitMix64 Gumbel-Max Lossless `T>0` Coupling**, **MTPLX `3.1.0` Neutral-Default Fast-Path + Native Metal Batch Replay (`c2..c4`)**, and **`O(N)` Incremental 128K Multi-Turn Prefix Caching**.

> **Headline Verified Results (Move 37 Round 4 Winner, 100% Lossless Speculative Decoding, `256/256` Exact AR Parity, `0.0 MB` Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Native NVFP4 DFlash2 + BF16-32K Shortlist + General-Parent Tree + Keyed Gumbel-Max + MTPLX 3.1.0 Batch Replay):** **177.8 tok/s** median `c1` (`T=0.0`, peak **235.7 tok/s** — **+40.3%** over R3), **156.9 tok/s** median `c1` (`T=0.6`, peak **208.8 tok/s** — **+17.3%**), **209.5 tok/s** thinking mode (**+32.4%**), **471.4 tok/s** `c4` sum decode (**285.8–288.3 tok/s** mixed-prompt agg E2E, **386.8 tok/s** CLI `c4`, **+42.8%** sum decode over R3), **359.8 tok/s** `c4` `T=0.6` sum decode, **MTPLX 3.1.0 Neutral-Default 4-client PASS** (`max_ttft = 340.9 ms`), **5,801 tok/s** 4K cold prefill (**91.8 ms** warm TTFT), **6,066 tok/s** 16K cold prefill (**3/3 Needle PASS**, **116.6 ms** warm TTFT), **128K 5-turn multi-turn (`124,960` tok) in `63.28 s` total wall-time** (**5/5 + all-5 recall PASS**, **18.71 GiB** peak RSS, **2.99 s** cold start), **18.75 GiB** peak RSS (`32K`), **0.0 MB** swap.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R3 DSpark Baseline):** **114.7 tok/s** median `c1` (`T=0.0`, peak **142.3 tok/s** — **3.57x** `mtplx` AR / **+30.6%** over `mtplx` DSpark), **104.8 tok/s** `c1` (`T=0.6`), **135.8 tok/s** thinking mode, **184.9 tok/s** `c4` agg E2E (**261.1 tok/s** sum decode, **4/4** exact `c1` vs `c4` parity), **2,394 tok/s** 4K cold prefill (**6.44x** `mtplx 3.1.0` Control 0), **2,467 tok/s** 16K cold prefill (**3/3 Needle PASS**), **3.29 s** cold start (**4.13x** faster), **18.97 GiB** peak RSS (**-2.56 GiB** wired arena savings).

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
| **Target + Built-in DSpark Drafter** | [`Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality`](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality) | ~18.75 GiB runtime RSS (MTPLX hybrid NVFP4 + MXFP8 MoE + Looped Transformer + embedded DSpark Block-8) |
| **Optional Native NVFP4 DFlash2 Drafter** (auto-detected if present) | [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated) (`dflash2/` sidecar, quantized from [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) | ~284 MiB NVFP4 weights + `df2-vocab-32k.u32` 32K shortlist (skips loading DSpark when active -> faster cold load & lower RSS!) |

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

- **Move 37 Round 4 (Native NVFP4 DFlash2 + General-Parent Tree + Keyed Gumbel-Max + MTPLX `3.1.0` Batch Replay & Neutral-Default Fast-Path + `128K` Multi-Turn):**
  - **Closed the sibling R3 gap & cut barrier waves:** Ported Block-Shared `ink_dspark_attn`, coalesced 64-TG `ink_dspark_rnn_fast/batch`, Magic-FP16 `Q4_G64` Half-NAX, fused `ink_kv_sconv_qkv_prep` (`-48` barriers / `-96` dispatches across 48 visits, 0-ULP bit-exact), and upgraded grouped NVFP4/MXFP8 MoE to `CNT_MAX=4` + threadgroup `sm_routes`/`sm_toks` + linear `tgid.x` (`B=8`: `-0.32 ms`, `B=16`: `-0.66 ms`, `B=32`: `-0.92 ms`).
  - **Native NVFP4 DFlash2 Drafter (`0.82 ms` GPU forward at `M=8`):** 12 custom Metal 4.1 + FP16 Half-NAX kernels (`ink_gemm_nvfp4_bf16_nax_m16`, Split-K `ink_gemm_nvfp4_nax_sk`, fused `ink_df2_norm16` SK-reduce, fused `ink_df2_conv1_norm` `-20` barriers, Block-Shared bidirectional `ink_df2_attn_batch`, sharded `ink_df2_topk16_pass1/2` over the 32K shortlist with auto-selected BF16-32K head on Apple Ultra `+12.3 agg tok/s`, and native NVFP4 rank-256 selector lattice `ink_df2_edges_nvfp4`). Preserves embedded DSpark as zero-config fallback (`--drafter dspark`).
  - **General-Parent Speculative Tree + Keyed SplitMix64 Gumbel-Max `T>0` Coupling:** Replaced star-of-chains tree indexing with packed arbitrary-parent `tree_anc_lo/hi[16]` in `ink_attn_decode_gqa3` and packed 3-tap causal `tree_taps[16]` across all 5 conv kernels + `Df2Calib` online logistic calibration + exact nucleus Gumbel-Max coupling (`256/256` exact AR parity at `T=0`, lossless exact top-k/top-p categorical distribution at `T>0` for both `c1` tree and `c4` batch).
  - **MTPLX `3.1.0` Neutral-Default Fast-Path + Zero-Overhead `server.py` + `O(N)` `128K` Multi-Turn Prefix Cache:** Explicit neutral sampling defaults (`min_p=0`, `repetition_penalty=1.0`, `logit_bias={}`) stay on the 4-way concurrent batched GPU DFlash2 fast-path with zero serialization; pre-allocated `ctypes` buffers + batched per-cycle SSE/event-loop emission (`4–8x` fewer wakeups); dynamic `--max-ctx` up to `131072` with incremental multi-turn prefix caching (`124,960`-token 5-turn multi-turn conversation in `63.28 s` total wall-time, `18.71 GiB` peak RSS, `0.0 MB` swap, `5/5` + all-5 recall PASS).

### Before / After Verified Benchmark Table

| Metric | M5 Max Control 0 (`mtplx 3.1.0 + mlx`) | M5 Max Move 37 R3 (`DSpark`) | M5 Ultra Move 37 R3 (`DSpark`) | **M5 Ultra Move 37 R4 (`NVFP4 DFlash2`)** |
| --- | ---: | ---: | ---: | ---: |
| **Cold Start** | 13.60 s | 3.29 s | 2.71 s | **3.53 s (`32K`) / 2.99 s (`128K`)** |
| **Peak RSS / Swap Delta** | — | 18.97 GiB / 0.0 MB | 19.12 GiB / 0.0 MB | **18.75 GiB (`32K`) / 18.71 GiB (`128K`) / 0.0 MB** |
| **`c1` `T=0.0` Median Decode** | 32.2 (AR) / 87.9 (DSpark) | 114.7 tok/s | 126.7 tok/s | **177.76 tok/s (+40.3% vs R3)** |
| **`c1` `T=0.0` Peak Decode** | 122.7 tok/s | 142.3 tok/s | 185.5 tok/s | **235.72 tok/s (`math_dp`, `code_fib` 235.0)** |
| **`c1` `T=0.6` Median / Peak Decode** | — | 104.8 / 138.9 tok/s | 133.7 / 210.5 tok/s | **156.89 / 208.82 tok/s (+17.3% med)** |
| **Thinking Mode Decode** | — | 135.8 tok/s (PASS) | 158.2 tok/s (PASS) | **209.53 tok/s (+32.4%, PASS)** |
| **`c4` `T=0.0` Sum Dec / Agg E2E** | — | 261.1 / 184.9 tok/s | 330.0 / 249.9 tok/s | **471.35 sum / 285.76 agg (+42.8% sum; CLI 386.8 agg)** |
| **`c4` `T=0.6` Sum Dec / Agg E2E** | — | 229.7 / 166.8 tok/s | 353.3 / 238.9 tok/s | **359.83 sum / 235.71 agg (CLI 339.0 agg)** |
| **MTPLX `3.1.0` Neutral-Default `c4`** | — | — | — | **288.31 (`T=0`) / 235.85 (`T=0.6`), `max_ttft=340.9 ms` (PASS)** |
| **4K Cold Prefill / Warm TTFT** | 371.7 tok/s / — | 2,394.4 tok/s / 121.2 ms | 5,834.3 tok/s / 148.1 ms | **5,801.4 tok/s / 91.8 ms (Needle PASS)** |
| **16K Cold Prefill / Warm TTFT** | — | 2,466.6 tok/s / 135.7 ms | 5,951.2 tok/s / 105.4 ms | **6,066.0 tok/s / 116.6 ms (3/3 Needle PASS)** |
| **128K 5-Turn Multi-Turn (`125K` ctx)** | — | — | — | **63.28 s wall / 18.71 GiB RSS / 0.0 MB swap (5/5 + all-5 PASS)** |
| **Exact AR Parity** | — | 128/128 | 128/128 | **256/256** |
| **Anthropic `/v1/messages` (NS + SSE)** | — | PASS | PASS | **PASS** |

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
| `--draft-k` | `7` | Speculative draft horizon `K` (`1..7`) |
| `--drafter` | `auto` | Drafter selection: `auto`, `dflash2`, `dspark`, or `none` (`INK_DRAFTER`) |
| `--dflash2-dir` | auto-detect | Path to NVFP4 DFlash2 sidecar directory (`INK_DFLASH2_DIR`) |
| `--max-ctx` | `32768` | Max global KV context length (`4096..131072`, `INK_MAX_CTX`) |
| `--q4-df2-head` | off (BF16 on Ultra) | Use Q4-32K shortlist head for DFlash2 (`INK_DF2_BF16_HEAD=0`) |
| `--no-dspark` | off | Disable speculative decoding (pure AR) |
| `--bf16-head` | off | Keep DSpark draft head in BF16 instead of Q4 |
| `--no-bayes-pruner` | off | Disable Bayes-optimal verify-depth pruning |
| `--q4-markov` | off | Use Q4 Markov head instead of exact Q8 Markov head |
| `--max-tree-br` | Auto (`2` Ultra) | Override `INK_MAX_TREE_BR` tree branching factor (`0..4`) |
| `--max-tree-b` | Auto (`8` `T=0`, `12` `T>0`) | Override `INK_MAX_TREE_B` max tree verify nodes (`8..16`) |
| `--c4-max-m` | `32` | Override `INK_C4_MAX_M` concurrent verify batch cap (`8..32`) |
| `--tree-penalty-ms` (`server.py`) | Auto (`0.8` Ultra) | Override `INK_TREE_PENALTY_MS` MoE extra-expert penalty (ms) |

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` / `INK2_MODEL_DIR` | auto-detect | Target weights path |
| `HOST` / `INK2_HOST` | `0.0.0.0` | Bind host |
| `PORT` / `INK2_PORT` | `8120` | Bind port |
| `MODEL_ID` / `INK2_MODEL_ID` | `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` | Served model ID |
| `DRAFT_K` / `INK2_DRAFT_K` | `7` | Speculative draft horizon `K` |
| `INK_DRAFTER` | `auto` | Drafter selection (`auto\|dflash2\|dspark\|none`) |
| `INK_DFLASH2_DIR` | auto-detect | Path to NVFP4 DFlash2 checkpoint directory |
| `INK_MAX_CTX` | `32768` | Max global KV context length (`4096..131072`) |
| `INK_DF2_BF16_HEAD` | Auto (`1` on Ultra) | Use BF16 (`1`) vs Q4 (`0`) 32K DFlash2 shortlist head |
| `PYTHON_BIN` / `INK2_PYTHON` | `.venv/bin/python` | Python interpreter path |
| `INK_MAX_TREE_BR` | Auto (`2` on Ultra) | Adaptive speculative tree branching factor (`0..4`) |
| `INK_MAX_TREE_B` | Auto (`8` `T=0`, `12` `T>0`) | Max speculative tree verify nodes (`8..16`) |
| `INK_C4_MAX_M` | `32` | Max batched verify tokens across concurrent streams (`8..32`) |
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

## 7. Acknowledgements & Credits

The Move 37 Round 4 optimizations in this engine build directly on open weights, research, and engineering breakthroughs shared by the local-LLM community:

- **`@haxlys_JH` & `@youssofal` (MTPLX `v3.1.0`)** — Target `Inkling-2-Mini-MTPLX-Optimized-Quality` hybrid NVFP4+MXFP8 checkpoint, **Native Metal Batch Replay (`c=4`)** concurrency architecture, and the **Neutral-Default Sampling Fast-Path** (keeping explicit neutral OpenAI defaults `min_p=0`, `repetition_penalty=1.0`, `logit_bias={}` on the batched GPU path with zero serialization):
  - X posts: https://x.com/haxlys_JH/status/2133843474118222162 and https://x.com/haxlys_JH/status/2133843871994159576
  - GitHub: https://github.com/youssofal/MTPLX ([`v3.1.0` release](https://github.com/youssofal/MTPLX/releases/tag/v3.1.0))
  - Hugging Face: https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality
- **`@CerebralCoding_` & `@ddalcu` (`mlx-serve v26.11.4`)** — Pioneering Apple Silicon **DFlash2 speculative decoding + tree verification** benchmarks (`204–261 tok/s` on Inkling-2-Mini) and open-source DFlash2 Metal/MLX serving integration:
  - X posts: https://x.com/CerebralCoding_/status/2126230441187213370, https://x.com/CerebralCoding_/status/2126230673660723439, and https://x.com/ddalcu/status/2126119551980949820
  - GitHub: https://github.com/CerebralCoding, https://github.com/ddalcu/mlx-serve ([`v26.11.4`](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.4), [PR `#1331`](https://github.com/ddalcu/mlx-serve/pull/1331))
- **`@grantoverton` (TensorFold / `grant-ai`)** — Native **NVFP4 DFlash2** quantized sidecar weights (`4over6` NVFP4 + `df2-vocab-32k.u32` 32K shortlist), plus open-source Metal reference designs for calibrated general-parent DFlash2 speculative trees and SplitMix64 keyed Gumbel-Max stochastic coupling:
  - X post: https://x.com/grantoverton/status/2127855259871740181
  - Hugging Face: https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated
- **`incoai` (`Inkling-2-Mini-DFlash2`)** — Base 5-layer Block-8 DFlash2 speculative drafter checkpoint trained for Inkling-2-Mini:
  - Hugging Face: https://huggingface.co/incoai/Inkling-2-Mini-DFlash2

---

## License

MIT License — see [LICENSE](LICENSE).
