# inkling2-mini-mtplx-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **`Inkling-2-Mini-MTPLX-Optimized-Quality`** with native **NVFP4 DFlash2** (plus embedded **Block-8 DSpark** fallback), **General-Parent Calibrated Speculative Trees**, **Keyed SplitMix64 Gumbel-Max Lossless `T>0` Coupling**, **MTPLX `3.1.0` Neutral-Default Fast-Path + Native Metal Batch Replay (`c2..c4`)**, and **`O(N)` Incremental 128K Multi-Turn Prefix Caching**.

> **Headline Verified Results (Move 37 Round 5 Winner — Native C++20 `inkling2-mtplx-http`, Multi-Slot `prefill_batch`, Dynamic `MAX_SLOTS=8`, Zero-RSS GPU Top-K, `256/256` Exact AR Parity, `0.0 MB` Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R5 Native C++20 `inkling2-mtplx-http` + NVFP4 DFlash2 + `prefill_batch` + `MAX_SLOTS=8` + Zero-RSS GPU Top-K):** **271.8 tok/s** peak `c1` (`code_fib`, **+15.3%** vs R4; **174.2 tok/s** median `T=0.0`), **166.4 tok/s** median `c1` (`T=0.6`, **+6.1%** vs R4; peak **225.2 tok/s** **+7.8%**), **210.2 tok/s** thinking mode, **292.1 tok/s** `c4` `T=0.0` agg E2E (**451.7** sum_dec, **`max_ttft = 150.6 ms`** = **2.26×** faster TTFT!), **265.6 tok/s** `c4` `T=0.6` agg E2E (**+12.7%** vs R4, **404.0** sum_dec **+12.3%**, **`max_ttft = 149.2 ms`**), **MTPLX 3.1.0 Neutral-Default `c4` PASS** (**288.4** `T=0` / **265.6** `T=0.6`, `max_ttft = 149.5 / 150.8 ms` = **2.28×** faster!), **NEW `c8` 8-way concurrent**: **392.3 tok/s** agg E2E (**585.4** sum_dec, `max_ttft = 273.5 ms`) at `T=0.0` & **374.7 / 528.3 tok/s** at `T=0.6` in just **18.50 GiB RSS** (**-0.25 GiB** vs R4 `c4`!), **5,778 tok/s** 4K cold (**88.8 ms** warm), **6,145 tok/s** 16K cold (**3/3 Needle PASS**, **115.8 ms** warm), **128K 5-turn (`124,960` tok) in `61.60 s` wall-time** (**-2.7%** vs R4, **18.34 GiB** peak RSS, **2.21 s** cold start **-26.1%**, **5/5 + all-5 recall PASS**), **3.28 s** cold start (`32K`), **0.0 MB** swap.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R5 Native C++20 `inkling2-mtplx-http` + Multi-Slot `prefill_batch` + `MAX_SLOTS=8` + Zero-RSS GPU Top-K):** **215.6 tok/s** peak `c1` (`T=0.0`, **141.6 tok/s** median), **133.6 tok/s** median `c1` (`T=0.6`, peak **185.2 tok/s** — **128/128** bit-exact GPU vs CPU Top-K), **160.9 tok/s** thinking mode (**+16.0%** vs R4), **231.8 tok/s** `c4` agg E2E (**353.1 tok/s** sum decode, **`max_ttft = 224.0 ms`** = **2.23x** faster than R4!), **MTPLX 3.1.0 Neutral-Default `c4` PASS** (**222.0** `T=0` / **193.8** `T=0.6`, `max_ttft = 240.0 / 242.7 ms` = **2.27x–2.42x** faster!), **NEW `c8` 8-way concurrent**: **302.0 tok/s** agg E2E (**434.1 tok/s** sum decode, `max_ttft = 396.7 ms`) at `T=0.0` & **271.2 / 387.4 tok/s** at `T=0.6` in just **18.49 GiB RSS**, **2,527 tok/s** 4K cold (**113.5 ms** warm), **2,601–2,623 tok/s** 16K cold (**+14.0%** vs R4, **3/3 Needle PASS**, **128.9 ms** warm), **128K 5-turn (`124,960` tok, `2,903 tok/s` @ 25K) in `110.82 s` wall-time** (**18.32 GiB** peak RSS, **2.43 s** cold start, **5/5 + all-5 recall PASS**), **0.0 MB** swap.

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

- **Move 37 Round 5 (Native C++20 `inkling2-mtplx-http` + Multi-Slot `prefill_batch` + Dynamic `MAX_SLOTS=8` + Zero-RSS Hybrid GPU Top-K + High-Occupancy Prefill Fusions):**
  - **Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`build/inkling2-mtplx-http`):** Eliminates Python FastAPI/Uvicorn/GIL/ctypes from the decode & SSE hot path with an O(1) native ByteLevel BPE detokenizer (`src/bpe_detok.hpp`), parallel cold start (`2.43 s` at 128K / `3.22–3.50 s` at 32K), 10 ms P-core `QOS_CLASS_USER_INTERACTIVE` spin-then-wait, full OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) + Anthropic (`/v1/messages` NS+SSE) support, and legacy `server.py` fallback via `INKLING_USE_PYTHON_SERVER=1`.
  - **`200×` Multi-Boundary `<|end_message|>` LRU Tokenizer Cache (`tokenizer_helper.py`):** Caches every `<|end_message|>` (`200010`) turn boundary `>= 512` chars plus exact full prompts (`0.055 ms` vs `10.98 ms` at 16K, exact `O(1)` tokenization on 128K multi-turn and warm sys+new-Q hits).
  - **Move 37 Multi-Slot Batched Prefill (`prefill_batch`):** Packs simultaneous `c2..c8` short prompts into ONE `forward_batch` (`1×` 17.87 GiB weight read instead of `4×–8×`) with parallel per-slot `fast::exp2` `ink_attn_prefill_flash` + last-row unembed gather + 3 ms adaptive coalesce — slashing `c4` & MTPLX `3.1.0` Neutral-Default `max_ttft` from `499–586 ms` down to **`224–243 ms`** (**2.23×–2.42×** faster, turning Neutral-Default `c4` from FAIL -> PASS on M5 Max!).
  - **Dynamic `MAX_SLOTS = 8` (`<= 64K`) / `4` (`128K`):** Unlocks **8-way concurrent `c8`** (`302.0 agg / 434.1 sum_dec` at `T=0`, `271.2 / 387.4` at `T=0.6`) with dedicated `PREFIX_SLOT = 7` (so `c4..c7` never evict the prefix cache) while keeping peak RSS at **18.49 GiB** (`-0.22 GiB` lower than R4's `c4` RSS via exact `MetalArena` sizing!) and **18.32 GiB** across 128K 5-turn (`0.0 MB` swap).
  - **Zero-RSS Hybrid Exact GPU Batched Top-K (`oMLX` PR `#6203` inspired) + High-Occupancy Prefill Fusions:** `ink_topk_f32_stage1`/`stage2` aliasing idle `moe_mid` (`0.00 MB` extra RAM, **128/128** bit-exact vs CPU) paired with 16-wide ARM64 NEON fallback (`vcgeq_f32`); far-past zero-`rel_proj` + `fast::exp2` `ink_attn_prefill_flash_nax`; fused `ink_moe_combine_mlp_sconv_prefill` (`-48` barriers, `-1.82 GB` @ 4K / `-7.3 GB` @ 16K DRAM); occupancy-tuned `ink_ctrl_apply_norm_qkv` (`M >= 16` Max / `M >= 28` Ultra, bit-exact BF16 rounding); `M <= 64` NAX `m16` and `fuse_qkv <= 63` (+14.0% 16K cold prefill on M5 Max!).

### Before / After Verified Benchmark Table

| Metric | M5 Max Control 0 (`mtplx 3.1.0`) | M5 Ultra Move 37 R3 (`DSpark`) | M5 Ultra Move 37 R4 (`NVFP4 DFlash2` + Python) | **M5 Ultra Move 37 R5 (`inkling2-mtplx-http` + `c8` + `prefill_batch`)** |
| --- | ---: | ---: | ---: | ---: |
| **Cold Start (`32K` / `128K`)** | 13.60 s | 2.71 s | 3.53 s / 2.99 s | **3.28 s (`-7.1%`) / 2.21 s (`-26.1%`)** |
| **Peak RSS / Swap (`32K` / `128K`)** | — | 19.12 GiB / 0.0 MB | 18.75 / 18.71 GiB / 0.0 MB | **18.50 (`c8`) / 18.34 GiB (`128K`) / 0.0 MB** |
| **`c1` `T=0.0` Median / Peak Decode** | 32.2 (AR) / 122.7 | 126.7 / 185.5 tok/s | 177.76 / 235.72 tok/s | **174.22 / 271.80 tok/s (`code_fib`, `+15.3%` peak)** |
| **`c1` `T=0.6` Median / Peak Decode** | — | 133.7 / 210.5 tok/s | 156.89 / 208.82 tok/s | **166.40 (`+6.1%`) / 225.16 tok/s (`+7.8%`)** |
| **Thinking Mode Decode** | — | 158.2 tok/s (PASS) | 209.53 tok/s (PASS) | **210.23 tok/s (PASS)** |
| **`c4` `T=0.0` Agg E2E / Sum Dec / TTFT** | — | 249.9 / 330.0 / — | 285.76 / 471.35 / 340.9 ms | **292.05 (`+2.2%`) / 451.70 / 150.6 ms (`2.26×` TTFT)** |
| **`c4` `T=0.6` Agg E2E / Sum Dec / TTFT** | — | 238.9 / 353.3 / — | 235.71 / 359.83 / — | **265.59 (`+12.7%`) / 404.03 (`+12.3%`) / 149.2 ms** |
| **MTPLX `3.1.0` Neutral-Default `c4`** | — | — | 288.31 / 235.85 (`340.9 ms`) | **288.40 / 265.60 (`149.5 / 150.8 ms`, `2.28×` TTFT, PASS)** |
| **`c8` `T=0.0` Agg E2E / Sum Dec / TTFT** | — | — | N/A (`MAX_SLOTS=4`) | **392.33 / 585.43 tok/s (`273.5 ms`, NEW)** |
| **`c8` `T=0.6` Agg E2E / Sum Dec / TTFT** | — | — | N/A (`MAX_SLOTS=4`) | **374.68 / 528.29 tok/s (`264.5 ms`, NEW)** |
| **4K Cold Prefill / Warm TTFT** | 371.7 tok/s / — | 5,834.3 / 148.1 ms | 5,801.4 / 91.8 ms | **5,777.7 tok/s / 88.8 ms (`-3.3%`, Needle PASS)** |
| **16K Cold Prefill / Warm TTFT** | — | 5,951.2 / 105.4 ms | 6,066.0 / 116.6 ms | **6,145.0 tok/s (`+1.3%`) / 115.8 ms (3/3 Needle PASS)** |
| **128K 5-Turn Multi-Turn (`125K` ctx)** | — | — | 63.28 s / 18.71 GiB RSS | **61.60 s (`-2.7%`) / 18.34 GiB RSS / 0.0 MB (5/5 + all-5 PASS)** |
| **Exact AR Parity & APIs** | — | 128/128 / Anthropic | 256/256 / Anthropic | **256/256 / OpenAI+Completions+Anthropic NS+SSE PASS** |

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
| `INK_MAX_SLOTS` | Auto (`8` at `<=64K`, `4` at `128K`) | Concurrent KV slot pool size (`2..8`; last slot reserved for prefix cache) |
| `INK_GPU_TOPK_MODE` | `hybrid` | Zero-RSS GPU Batched Top-K mode (`hybrid\|all\|off`) |
| `INKLING_USE_PYTHON_SERVER` | `0` | Set `1` to fall back to legacy Python `server.py` instead of native C++20 `build/inkling2-mtplx-http` |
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

The Move 37 Round 4 & Round 5 optimizations in this engine build directly on open weights, research, and engineering breakthroughs shared by the local-LLM community:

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

- **`@bleugreen` & `@jundot` (`oMLX` PR `#6203`)** — Exact GPU batched Top-K verification architecture that inspired our zero-RSS `ink_topk_f32_stage1`/`stage2` hybrid Metal kernels (aliasing idle `moe_mid`, 128/128 bit-exact vs CPU):
  - GitHub: https://github.com/jundot/omlx/pull/6203

---

## License

MIT License — see [LICENSE](LICENSE).
