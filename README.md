# inkling2-mini-mtplx-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **`Inkling-2-Mini-MTPLX-Optimized-Quality`** with native **NVFP4 DFlash2** (plus embedded **Block-8 DSpark** fallback), **General-Parent Calibrated Speculative Trees**, **Keyed SplitMix64 Gumbel-Max Lossless `T>0` Coupling**, **MTPLX `3.1.0` Neutral-Default Fast-Path + Native Metal Batch Replay (`c2..c4`)**, and **`O(N)` Incremental 128K Multi-Turn Prefix Caching**.

> **Headline Verified Results (Move 37 Round 9 — Elastic 64-Slot Contiguous Global KV Pool (`c64` `2,138.8 sum` @ `19.58 GiB` RSS!), Full `prop_k=7` Heterogeneous `c64` Bayes Packing, 3-Bucket Wave MoE up to `M=384`, Bank-Free Padded `smW[64][72]` NVFP4 & Q4 `m64` DFlash2, `BM=128` Direct-Device Unembed/Router, `0-KB` Split-K `m64`, 4-Thread Overlapped PSO (`1.63 s` Load!), Zero-Extra-Pass Inline Prefix Checkpoint + Greedy Unbalanced Tail Rule, Prompt-Region `16→12→10→8`-Gram `K=31→63` PLD & Self-Verified LCP Tokenizer, `0.0 MB` Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R9 Winner, 64 Elastic Slots):** **1.63–1.65 s** weights + all 128 PSOs load (**2.20 s** `128K` / **3.27 s** `32K` cold start; `18.37 → 19.72 GiB` peak RSS across **`c64` + `16K`**, `18.16 GiB` at `128K`, **0.0 MB** swap, **0** IOGPU errors), **NEW `c64` 64-way concurrent**: **1,431.06 agg / 2,138.78 sum_dec tok/s** (`T=0.0`, `799.3 ms` `max_ttft`, `16,384` toks @ `19.58 GiB` RSS!) & **1,324.38 agg / 1,951.38 sum_dec** (`T=0.6`, `801.0 ms`), **`c32` 32-way concurrent**: **1,005.09 agg (`+3.7%`) / 1,526.46 sum_dec (`+6.3%`)** (`T=0.0`, `433.6 ms`) & **961.29 agg (`+8.9%`) / 1,397.29 sum_dec (`+6.4%`)** (`T=0.6`), **`c16` 16-way concurrent**: **685.25 agg (`+2.0%`) / 1,031.97 sum_dec (`+8.1%`!)** (`T=0.0`, `275.0 ms`) & **638.04 agg / 965.63 sum_dec (`+6.5%`)** (`T=0.6`), **`c8` 8-way concurrent**: **478.41 agg (`+7.6%`) / 667.94 sum_dec (`+12.0%`!)** (`T=0.0`, `199.0 ms`) & **433.17 agg (`+3.8%`) / 650.16 sum_dec (`+7.0%`)** (`T=0.6`), **`c4` concurrent**: **310.38 / 425.86** (`T=0.0`, `131.4 ms`) & **296.95 agg (`+5.0%`) / 421.30 sum** (`T=0.6`, `137.5 ms`), **MTPLX 3.1.0 Neutral-Default `c4` PASS** (**298.07** `T=0` / **268.74** `T=0.6`, `135.5/139.0 ms`), **`c1` `T=0.0`**: **177.21 med (`+5.7%`) / 249.13 peak (`+17.3%`)** (`71.2–90.0 ms` TTFT), **350.18 tok/s** verbatim `file_edit` PLD (**`+32.4%`** vs R8 `264.40`, `1,257` toks, PASS), **208.73 tok/s** thinking (PASS), **6,010.3 (`7,138.0` raw C++) / 6,576.9 (`+3.9%`!) / 6,371.6–6,373.7 (`+1.9%`!) tok/s** 4K / 8K / 16K cold prefill (**3/3 16K Needle PASS**!), **65.1 ms** 4K warm (**`-21.7%`!** `4113/4125` cached) & **71.1 ms** 16K warm (`16124/16133` cached), `128K --max-ctx 131072` smoke PASS, Zero-Xcode Runtime `.metal` parity PASS (`0.0000` debug==fused), `/v1/completions` NS+SSE & Anthropic `/v1/messages` NS+SSE PASS, **`ALL_PASS=True`**.
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R8 Winner, 32 Slots):** **2.18 s** `128K` / **3.02 s** `32K` cold start (`18.26 → 19.07 GiB` RSS across **`c32`** = `+0.31 GiB` for **`2×` slots**, `18.17 GiB` at `128K`, **0.0 MB** swap, **0** IOGPU errors), **NEW `c32` 32-way concurrent**: **969.04 agg / 1,436.48 sum_dec tok/s** (`T=0.0`, `429.3 ms` `max_ttft`, `8,192` toks in `8.45 s`!) & **883.09 agg / 1,313.79 sum_dec** (`T=0.6`, `435.0 ms` `max_ttft`), **`c16` 16-way concurrent**: **671.88 agg (`+10.5%`–`+13.1%`) / 954.60 sum_dec (`+16.0%`–`+19.8%`!)** (`T=0.0`, `275.1 ms` `max_ttft`) & **628.87 agg (`+6.2%`–`+13.7%`) / 907.11 sum_dec (`+7.8%`–`+15.2%`)** (`T=0.6`, `274.3 ms`), **`c8` 8-way concurrent**: **444.47 agg (`+3.0%`–`+3.8%`) / 596.21 sum** (`T=0.0`) & **417.26 agg (`+3.6%`–`+8.5%`) / 607.69 sum (`+4.8%`–`+9.0%`)** (`T=0.6`, `195.4 ms` `max_ttft`), **`c4` concurrent**: **312.99 agg (`+3.4%`–`+4.9%`) / 436.45 sum (`+6.9%`)** (`T=0.0`, **`131.0 ms` `max_ttft` `-16.6%`!**) & **282.82 / 412.75 sum** (`T=0.6`, `137.7 ms`), **MTPLX 3.1.0 Neutral-Default `c4` PASS** (**302.55** `T=0` **`+5.9%`** / **290.88** `T=0.6` **`+3.9%`**, `136.7/139.8 ms` `-12.0%` TTFT!), **264.40 tok/s** verbatim `file_edit` escalating 8-gram (**`+2.6%`** vs R7 `257.59`, exact `783` toks, PASS), **217.20 tok/s** thinking (PASS), **`c1` `T=0.0` `71.0–90.2 ms` TTFT (`-10.2%`)** (`math_dp` **212.38 tok/s `+25.8%`**, `167.61` med), **6,034.5 / 6,330.1 / 6,253.5–6,261.9 tok/s** 4K / 8K / 16K cold prefill (**`+3.0%` / `+2.2%` / `+2.5%`**, **`0.000000`** bit-exact `nax128_bk128` vs `nax64_sb`, **3/3 16K Needle PASS**!), **83.1 ms** 4K warm (`-7.0%`) & **72.3 ms** 16K warm TTFT, `128K --max-ctx 131072` smoke PASS, Zero-Xcode Runtime `.metal` parity PASS (`0.0000` debug==fused), `/v1/completions` NS+SSE & Anthropic NS+SSE PASS, **`ALL_PASS=True`**.
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R7 Winner, `nax16_db` + `INK_MOE_NAX_MIN_M=24` + Two-Regime `HETERO_BATCH=1` + `MAX_SLOTS=16`):** **2.18 s** cold start (`18.20 → 18.76 GiB` RSS across `c16` = `+0.33 GiB` for `2×` slots, `18.19 GiB` at `128K`, **0.0 MB** swap, **0** IOGPU errors), **271.13 tok/s** peak `c1` (`code_fib`, **172.27** median `T=0.0`, **`79.1–98.4 ms` TTFT** `-14.8%`, **`256/256` exact `AR==DFlash2`**!), **257.59 tok/s** verbatim `file_edit` escalating 8-gram (**`+33.7%`** vs R6 `192.7`, PASS, `783` toks), **167.27 tok/s** median `c1` (`T=0.6`, peak **224.55**), **216.00 tok/s** thinking (PASS), **298.34–302.8 agg** `c4` (`T=0.0`, `+1.6%–3.1%`) & **281.06 agg** `c4` (`T=0.6`, `+2.0%`), **MTPLX 3.1.0 Neutral-Default `c4` PASS** (**285.71** `T=0` / **279.96** `T=0.6` **`+5.5%`**, `155.3/158.7 ms` TTFT), **`c8` 8-way concurrent**: **427.99–431.7 agg (`+6.0%–6.9%`!) / 571.6–609.1 sum** (`T=0.0`) & **384.75–402.7 agg / 557.7–579.6 sum (`+5.5%–9.7%`!)** (`T=0.6`), **`c16` 16-way concurrent (NEW! `2×` slots)**: **593.94–608.1 agg / 796.7–823.2 sum** (`T=0.0`, **`285.1 ms` `max_ttft`**, **`+47%–51%`** over R6 max `c8`!) & **553.17–592.1 agg / 787.4–841.1 sum** (`T=0.6`, `286.5 ms` `max_ttft`), **`HETERO=1` vs `HETERO=0`**: **`+29.49 pp` acceptance efficiency** (`39.31% → 68.80%`!), **`nax16_db` `1.162×–1.282×`** (`0.000000` diff vs `nax64_sb` across all 201,088 logits at `M=24,32,64`!), **5,856 / 6,193 / 6,104–6,119 tok/s** 4K / 8K / 16K cold prefill (**`+3.2%` / `+2.2%` / `+0.6%`**, **3/3 Needle PASS**), **72.5 ms** 16K warm TTFT (`-2.9%`), `128K --max-ctx 131072` smoke PASS, `/v1/completions` NS+SSE & Anthropic NS+SSE PASS, **`ALL_PASS=True`**.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R7: `BM=16` DB NAX MoE + Two-Regime `HETERO_BATCH` + `MAX_SLOTS=16` (`c16`) + Batched Multi-Slot DF2 Observe + `BM=64` Q4 Head + 2-Barrier FA + Escalating 8-Gram, preserving FP32 post-scale `grp4` & `128K` multi-turn):** **18.19 → 18.67 GiB** RSS (`+0.18 GiB` only for `2×` slots, **0.0 MB** swap, **0** IOGPU errors), **219.06 tok/s** peak `c1` (`T=0.0`, `ttft = 104–123 ms` `-22%`, **`256/256` exact `AR==DFlash2`**!), **241.98 tok/s** `file_edit` escalating 8-gram (**`+22.6%`**, exact `744` tok), **`c16` 16-way concurrent**: **427.12 agg / 602.10 sum_dec** (`T=0.0`, **`+55.7%`**, **`max_ttft = 0.467–0.566 s` = `19.2×–23.3×` faster**!) & **352.35 agg / 515.41 sum_dec** (`T=0.6`, **`+43.8%`**, **`max_ttft = 0.534–0.552 s` = `21.8×–22.5×` faster**!), **`HETERO=1` vs `HETERO=0`**: **`+27.2–28.7 pp` acceptance efficiency** (`40.2% -> 67.5–68.9%`), **`nax16_db` `1.135×–1.205×`** (`0.000000` diff vs `nax64_sb` across all 201,088 logits at `M=24,32,64`!), **batched DF2 observe `0.21–0.41 ms`** (`11×–12×` faster!), **2,779.7 tok/s** 6K cold (**`+18.8%`**), **2,555.7 tok/s** 24K cold (**`+9.4%`**, **3/3 Needle PASS**), **144.5 ms** warm 6K (**`-23.8%`**) & **208.6 ms** warm 24K (**`-13.9%`**), `128K --max-ctx 131072` auto-4-slot PASS (`19.47 GiB` virtual KV), Anthropic NS+SSE & `/v1/completions` PASS, **`ALL_PASS=True`**.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R6 `nax64_sb` + `grp4` + 576-TG `o_sconv` + `TokGuard` `c8` + Split-KV Warm Tail + 8-Gram Hybrid):** **3,554.3 tok/s** standalone 4K prefill (**+46.2%** vs R5 `2,431.8` via 8 KB `nax64_sb` + eager `scratch_arena`, bit-exact top-3!), **213.1 tok/s** peak `c1` (`T=0.0`, **143.3 tok/s** median, `math_dp` **169.5** **+14.2%**; **128/128** exact `AR==DFlash2`), **123.0 tok/s** median `c1` (`T=0.6`, peak **186.4**), **151.2 tok/s** thinking mode, **302.5–305.1 tok/s** `c8` `T=0.0` agg (**+38.3%–39.5%** vs R5 `218.8`, **394.4** sum_dec, **`avg_ttft = 220.0–238.4 ms`** = **1.73×–1.87×** faster via zero-penalty `TokGuard` + `var_mode` `fuse_qkv`!), **299.8–301.8 tok/s** `c8` `T=0.6` agg (**384.3** sum_dec, **`8/8`** exact `prefill_batch` 1-tok parity), **224.5–243.8 tok/s** `c4` `T=0.0` agg (**329.1** sum_dec, `180.9–234.1 ms` TTFT), **MTPLX 3.1.0 Neutral-Default `c4` PASS** (**216.2** `T=0` / **191.1** `T=0.6`), **2,548.6 tok/s** 16K cold HTTP (**3/3 Needle PASS**), **`98.1 ms`** 16K warm prefix cache (**-22.4%** vs R5 `126.4 ms` via Split-KV warm tail!), **18.17 cold / 18.49 GiB peak RSS** (**18.15 GiB** at `128K --max-ctx 131072` via lazy `kv_arena`), **0.0 MB** swap, **ALL_PASS=True**.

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

- **Move 37 Round 9 (Elastic 64-Slot Contiguous Global KV Pool (`c64` `2,138.8 sum`!), Full `prop_k=7` Heterogeneous `c64` Packing, Bank-Free Padded `smW[64][72]` NVFP4 & Q4 `m64` DFlash2, `BM=128` Direct-Device Unembed/Router, `0-KB` Split-K `m64`, 4-Thread Overlapped PSO, Zero-Extra-Pass Inline Prefix Checkpoint + Greedy Unbalanced Tail Rule, Prompt-Region `K=31→63` PLD & Self-Verified LCP Tokenizer):**
  - **Move 37 Elastic Contiguous Global KV Pool (`MAX_SLOTS=64`, `UNIT_GLOBAL_CTX=8192`) + Full `prop_k=7` Heterogeneous `c64` Packing:** Slices Global KV as `[HKV, 64 * 8192, HD]` (`16.0 GiB` virtual — **HALF** of R8's `32.0 GiB` while **DOUBLING `MAX_SLOTS` `32 → 64`**!) with a `uint64_t` contiguous `span = 1..4` allocator (`c64@8K / c32@16K / c16@32K`, auto-4-slot `128K` preserved), `16 MiB` Metal 4.1 const ring (`4 MiB`/slot), `512`-row DFlash2 shortlist buffers (`+35 MiB`), and 3-Bucket Concurrent Wave MoE extended to **`M <= 384`** (`sm_ids[384*8]`, `c64_max_m=384`, `prop_k=7`) — unlocking **`c64` `1,431.06 agg / 2,138.78 sum`** (`T=0.0`) & **`1,324.38 agg / 1,951.38 sum`** (`T=0.6`) at **`19.58 GiB` RSS (`0.0 MB` swap)**!
  - **Bank-Free Padded `smW[64][72]` + Prefetch NVFP4 & Q4 `m64` DFlash2 + `BM=128` Direct-Device Unembed/Router + `0-KB` Split-K `m64`:** Added `ink_gemm_nvfp4_bf16_nax_m64` (0-KB direct-device `tX` + `9.2 KiB` bank-free padded `smW[64][72]` + software-pipelined `uint4` DRAM prefetch, `3 TGs/core`, `4×` fewer NVFP4 DFlash2 weight reads across `c8..c64`), upgraded `ink_gemm_q4_nax_m64` to the same bank-free 0-KB `tX` layout, added `ink_gemm_bf16_nax_m128_out` (`4×` fewer 922 MB unembed reads for `lm_rows > 32` + prefill router `M > 256`), and added `0-KB` Split-K `ink_gemm_bf16_nax_sk_m64` for `M = 33..128` (`ctrl_down`, `o_proj`, `router`) — lifting **`c8` `+12.0%` sum (`667.9`)**, **`c16` `+8.1%` sum (`1,032.0`)**, and **`c32` `+6.3%` sum (`1,526.5`) / `+8.9%` `T=0.6` agg (`961.3`)**!
  - **4-Thread Parallel PSO Overlapped with Weights Load (`1.63–1.65 s` Total!) + Zero-Extra-Pass Inline Prefix Checkpoint + Greedy Unbalanced Tail Rule + Self-Verified LCP Tokenizer:** Creates only `p_first_touch` + `p_quant_q4` synchronously and compiles all 126 remaining PSOs across 4 threads during `weights.load()` (completely hiding PSO creation behind the 17.87 GiB SSD read); captures 48-visit conv states inline inside a SINGLE `prefill()` call (for both `par_conv` and `do_ckpt_seq` tail chunks!) at exact `<|end_message|><|message_user|><|content_text|>` boundary and commits AFTER token 0 streams; keeps `n_tokens % 4096 <= 256` on `4096` (`nax128_bk128`) + fast 3-bucket tail (`+313 tok/s` 4K recovery, **`6,576.9` 8K `+3.9%`**, **`6,371.6–6,373.7` 16K `+1.9%`**, **`65.1 ms` 4K warm `-21.7%`**); adds 1-token-overlap self-verified LCP caching in `tokenizer_helper.py`.
  - **Prompt-Region `16→12→10→8`-Gram Cooldown-Bypass Escalating `K=31→63` PLD (`StreamEvent::toks[64]`):** Longest-suffix matching with prompt-region priority, immediate `>=10`-gram cooldown bypass, `K=31→63` escalation (`B <= 64`) with zero-RSS exact conv rollback+replay on edit boundaries (while capping self-generated matches to `B <= 8`), rocketing **`file_edit` `+32.4%` (`264.40 → 350.18 tok/s`, `1,257` toks, PASS)** and **`c1 T=0.0` `+5.7% med / +17.3% peak` (`177.21 / 249.13`)**!

- **Move 37 Round 8 (3-Bucket Concurrent Wave MoE + `BM=128 BK=128 LDS=136` Prefill Rocket + Split-K NAX `ctrl_down`/`router`/`o_proj` + `MAX_SLOTS=32` (`c32` `1,436.5 sum`!) + Batched DF2 Shortlist Head + UltraFusion Eager Conv States & `NSActivityLatencyCritical`):**
  - **Move 37 3-Bucket Concurrent Wave MoE (`ink_router_select_sk_and_split_tiles`, `M = 24..256`):** Fuses Split-K `BM=32` NAX router reduction with 3-bucket expert routing and dispatches `c <= 4` zero-barrier FP32 post-scale `grp4` (preserving MTPLX's exact FP32 post-scale math, aliasing idle `moe_mid + 8 MiB` with `0` extra RSS and skipping `moe_gather`), `5 <= c <= 16` `nax16_db`, and `c > 16` `nax64_sb` (`1×` weight read!) concurrently in ONE wave before ONE barrier — cutting full-pass verify latency **`-7.7%` to `-16.4%`** across `M = 24..256` (`M=48`: `51.12 -> 44.68 ms`, `M=96`: `70.85 -> 59.26 ms`, `M=128`: `77.29 -> 65.69 ms`, `M=256`: `104.63 -> 94.91 ms`).
  - **Prefill MoE Rocket (`ink_moe_{gu,down}_{nvfp4,mxfp8}_nax128_bk128`, `0.000000` bit-exact vs `nax64_sb`):** 8-SG `BM=128 BN=64 BK=128` padded `LDS=136` kernels with software-pipelined DRAM prefetch across `op.run`, Pareto-gated at `M >= 3072` (`INK_MOE_NAX128_MIN=3072`) so 2K stays on `nax64_sb` (`6,429 tok/s`) while 4K/8K/16K cold HTTP prefill climb to **`6,034.5 / 6,330.1 / 6,253.5–6,261.9 tok/s`** (`+3.0% / +2.2% / +2.5%`, `7,096` raw 4K, 3/3 16K Needle PASS).
  - **Eliminated 80-Core M5 Ultra GPU Starvation & Batched DFlash2 Head Scaling:** Split-K `BM=32` NAX for `ctrl_down` (`M=17..256`), `router_w` (`M=24..256`), and fused `o_proj + p_sk_attn_sconv` (`M=9..128`, `-48` barriers); zero-TG-mem direct-device `ink_gemm_bf16_nax_m32_dd` (`M=17..32`); single-barrier `red[16][4]` `ink_ctrl_down_{qkv_,}b16`; kept exact FP32 `p_ctrl_mix_{qkv_,}h` for `M <= 16` (A/B-proven cleaner & faster at `M=12..16`); upgraded DFlash2 shortlist head to `p_unembed_nax_m32` (`c4`: `2.86 -> 2.33 ms` `-18.5%`) and `p_gemm_q4_nax_m64` at `head_rows >= 48` (`c8/c16/c32`: `-10%` to `-6%`, `16×` less DRAM at `c32`).
  - **Unlocked `MAX_SLOTS=32` (`c32` on `>= 256 GiB` Macs) + UltraFusion Dual-Die Eager Conv States + Zero-Waste Scratch Slab & `NSActivityLatencyCritical`:** Widened all slot arrays, `logits_buf`/`argmax_buf`/`TOPK` (`256` rows, fixing `64`-row `TOPK_OI_OFF` overlap!), and `df2_*` scratch buffers to `32` slots (`256` tokens/step) while keeping 3-row recurrent conv states (`~117 MiB`) GPU-first-touched in a single exact-sized `1.58/1.69 GiB` `scratch_arena` slab on UltraFusion and `xp_*`/KV lazy in `kv_arena` — delivering **`c32` `969.04 agg / 1,436.48 sum_dec`** (`T=0`) & **`883.09 / 1,313.79`** (`T=0.6`) and **`c16` `671.88 / 954.60` (`+16.0%` sum!)** at just **`19.07 GiB` peak RSS (`0.0 MB` swap, `0` IOGPU errors)**!

- **Move 37 Round 7 (Double-Buffered `BM=16` NAX MoE `nax16_db` + Two-Regime Global-Max `HETERO_BATCH` + `MAX_SLOTS=16` (`c16`) + `11×–12×` Batched Multi-Slot DF2 Observe + `BM=64` Q4 Shortlist Head + 2-Barrier FA + Escalating 8-Gram PLD):**
  - **Double-Buffered `BM=16` NAX MoE (`ink_moe_{gu,down}_{nvfp4,mxfp8}_nax16_db`) + M5 Ultra `INK_MOE_NAX_MIN_M=24` Crossover:** Eliminates the `BM=64` row-padding cliff across `M = 24..192` with **`0.000000` bit-identical parity** vs `nax64_sb` across all 201,088 logits (`M=24, 32, 64`), delivering **`1.162×–1.282×` faster** full-pass MoE on M5 Ultra 80C (`1.135×–1.205×` on M5 Max 40C) while preserving FP32 post-scale `grp4` below the crossover. Controlled 4-way M5 Ultra A/B (`MIN_M ∈ {20, 24, 33} × HETERO ∈ {0, 1}`) locked `moe_nax_min = 24` as the optimal 80-core default.
  - **Two-Regime Global-Max Heterogeneous Bayes Packing (`INK_HETERO_BATCH=1`):** Dynamically packs heterogeneous per-stream draft lengths across `c4..c16` against the two-regime (`grp4` vs `nax16_db`) latency model, lifting speculative acceptance efficiency **`+29.49 pp`** on M5 Ultra (`39.31% → 68.80%`) and **`+27.2–28.7 pp`** on M5 Max (`40.2% → 67.5–68.9%`).
  - **`MAX_SLOTS=16` (`c16`) on Lazy `kv_arena` + `11×–12×` Batched Multi-Slot DFlash2 Observe (`ink_df2_pack_taps_batch`) + `BM=64` Q4 Shortlist Head + 2-Barrier FlashAttention + `INK_DF2_PREFILL_WIN=512` + Escalating 8-Gram PLD:** Doubles concurrency to 16 simultaneous slots for only `+0.33 GiB` RSS (`18.76 GiB` peak, `0.0 MB` swap), pushing M5 Ultra `c16` to **593.9–608.1 agg / 796.7–823.2 sum (`285 ms` `max_ttft`)**, `c8` to **428.0–431.7 agg**, `file_edit` to **257.6 tok/s (`+33.7%`)**, and 4K/8K/16K cold prefill to **5,856 / 6,193 / 6,104–6,119 tok/s**.

- **Move 37 Round 6 (8 KB Single-Buffered `nax64_sb` MoE + `grp4` Tiled MoE + 576-TG Fused `o_sconv` w/ `tree_taps` + Zero-Penalty `TokGuard` + Split-KV Warm Tail + 8-Gram Hybrid + Split Lazy/Eager Arenas):**
  - **Single-Buffered `8 KB` 4-TG/Core NAX MoE (`nax64_sb`) + Chunk-4 Tiled Grouped MoE (`grp4`):** Replaced double-buffered `16 KB` `nax` MoE with `8 KB` `ink_moe_{gu,down}_{nvfp4,mxfp8}_nax64_sb` (doubling occupancy to 4 TGs/core -> **`3,554.3 tok/s` standalone 4K prefill, `+46.2%`** vs R5 `2,431.8`!) and upgraded `2 <= M < 33` MoE to `ink_router_select_and_tiles4` + `ink_moe_*_grp4` (`4×` better SM load balance on hot experts, `260/260` bit-exact!).
  - **Fused 576-TG `ink_gemv_bf16_o_sconv_{b1,mb}` with General-Parent `tree_taps[16]`:** Eliminates 48 dispatches, 48 GPU barriers, and 48 `o_out` DRAM roundtrips per `M <= 8` decode/verify step (supporting both linear and arbitrary branching DFlash2 trees at 100% occupancy on both 40C M5 Max and 80C M5 Ultra).
  - **Zero-Penalty `TokGuard` (`open_conns` + `inflight_tok`) + `var_mode` `fuse_qkv` (`M <= 512`) + Hardware-Aware `c8_max_m`:** Removes the `3 ms` `c1` sleep and `pending >= 4` split so `c8` packs all 8 simultaneous prompts into ONE `prefill_batch` (`-48` barriers / `-96` dispatches, slashing `c8` TTFT `273.5 -> 186.0 ms` on M5 Ultra and `411.7 -> 220.0–238.4 ms` on M5 Max!). Widens `logits_buf`/`argmax_buf`/GPU Top-K to `64` rows with A/B-proven `c8_max_m = 32` default on both M5 Max and M5 Ultra (`32` strictly beats `48`/`64` on M5 Ultra 80C by staying inside `grp4` MoE + single-pass `unembed_nax_m32`; overrideable via `INK_C8_MAX_M=32..64`).
  - **Split-KV Warm Prefix Cache Tail (`M=16..32, pos>=1024`) + Zero-Cost 8-Gram Hybrid (`INK_NGRAM=1`):** Routes warm prefix suffixes to 512-TG Split-KV `p_attn_decode_gqa3`, slashing 16K warm TTFT **`126.4 -> 98.1 ms` (`-22.4%`)**; adds greedy-only exact 8-gram prompt-lookup with inline drafter observe flush (`EXACT_PARITY_8GRAM=PASS`).
  - **Split Lazy `kv_arena` (`16 GiB` slabs) + Eager First-Touched `scratch_arena` + `15 ms` P-Core Spin-Then-Wait + `caffeinate -dims` & Zero-Xcode `.metal` Fallback:** Eliminates first-prefill scratch page faults while keeping `128K` startup RSS at just **`18.15 GiB`** (`0.00 MB` swap), precompiles `build/inkling2_mtplx.metallib` when Xcode is present, and seamlessly falls back to runtime Metal 4.1 compilation on zero-Xcode Macs.

### Before / After Verified Benchmark Table (Apple M5 Ultra 512 GiB)

| Metric | M5 Ultra Move 37 R7 (`nax16_db` + `HETERO` + `c16`) | M5 Ultra Move 37 R8 (3-Bucket Wave + `nax128_bk128` + `c32`) | **M5 Ultra Move 37 R9 (Elastic `c64` + `m64` DF2/Unembed + Inline Ckpt + `K=63` PLD)** | R8 → R9 Delta |
| --- | ---: | ---: | ---: | ---: |
| **Weights + 128 PSOs / Cold Start (`128K` / `32K`)** | 2.18 s / ~2.2 s | 2.18 s (`128K`) / 3.02 s (`32K`, 32 slots) | **`1.63–1.65 s` load / 2.20 s (`128K`, 4 slots) / 3.27 s (`32K`, 64 slots)** | **`2×` slots (`64`), PSOs hidden** |
| **Peak RSS / Swap (`32K` / `128K`)** | 18.20 → 18.76 GiB (`c16`) / 0.0 MB | 18.26 → 19.07 GiB (`c32`) / 0.0 MB | **18.37 → 19.58 (`c64`) / 19.72 GiB peak (`18.16` @ `128K`) / 0.0 MB** | `+0.51 GiB` for **`2×` slots (`c64`)** |
| **`c1` `T=0.0` Med / Peak / TTFT** | 172.3 / 271.1 / `79.1–98.4 ms` | 167.61 / 212.38 / `71.0–90.2 ms` | **177.21 med / 249.13 peak (`71.2–90.0 ms`)** | **`+5.7%` med, `+17.3%` peak** |
| **Verbatim `file_edit` PLD (PASS)** | 257.59 tok/s (`783` tok) | 264.40 tok/s (`783` tok) | **350.18 tok/s (`1,257` tok, `K=31→63`, PASS)** | **`+32.4%`** (`+81.7%` vs R6) |
| **Thinking Mode Decode** | 216.00 tok/s (PASS) | 217.20 tok/s (PASS) | **208.73 tok/s (PASS)** | Exact PASS |
| **`c4` `T=0.0` Agg / Sum / `max_ttft`** | 298.34–302.8 / 408.4 / 157.1 ms | 312.99 / 436.45 / 131.0 ms | **310.38 / 425.86 / 131.4 ms** | Parity |
| **`c4` `T=0.6` Agg / Sum / `max_ttft`** | 281.06 / 396.7 / 156.6 ms | 282.82 / 412.75 / 137.7 ms | **296.95 / 421.30 / 137.5 ms** | **`+5.0%` agg, `+2.1%` sum** |
| **MTPLX `3.1.0` Neutral-Default `c4`** | 285.71 / 279.96 (`155.3 / 158.7 ms`) | 302.55 / 290.88 (`136.7 / 139.8 ms`) | **298.07 / 268.74 (`135.5 / 139.0 ms`, PASS)** | **`-0.9%` TTFT, PASS** |
| **`c8` `T=0.0` Agg / Sum / `max_ttft`** | 427.99–431.7 / 571.6–609.1 | 444.47 / 596.21 (`203.8 ms`) | **478.41 / 667.94 (`199.0 ms`)** | **`+7.6%` agg, `+12.0%` sum** |
| **`c8` `T=0.6` Agg / Sum / `max_ttft`** | 384.8–402.7 / 557.7–579.6 (`200.2 ms`) | 417.26 / 607.69 (`195.4 ms`) | **433.17 / 650.16 (`200.2 ms`)** | **`+3.8%` agg, `+7.0%` sum** |
| **`c16` `T=0.0` Agg / Sum / `max_ttft`** | 593.94–608.1 / 796.7–823.2 (`285.1 ms`) | 671.88 / 954.60 (`275.1 ms`) | **685.25 / 1,031.97 (`275.0 ms`)** | **`+2.0%` agg, `+8.1%` sum** |
| **`c16` `T=0.6` Agg / Sum / `max_ttft`** | 553.17–592.1 / 787.4–841.1 (`286.5 ms`) | 628.87 / 907.11 (`274.3 ms`) | **638.04 / 965.63 (`276.0 ms`)** | **`+1.5%` agg, `+6.5%` sum** |
| **`c32` `T=0.0` Agg / Sum / `max_ttft`** | N/A (`MAX_SLOTS=16`) | 969.04 / 1,436.48 (`429.3 ms`) | **1,005.09 / 1,526.46 (`433.6 ms`)** | **`+3.7%` agg, `+6.3%` sum** |
| **`c32` `T=0.6` Agg / Sum / `max_ttft`** | N/A (`MAX_SLOTS=16`) | 883.09 / 1,313.79 (`435.0 ms`) | **961.29 / 1,397.29 (`438.9 ms`)** | **`+8.9%` agg, `+6.4%` sum** |
| **`c64` `T=0.0` Agg / Sum / `max_ttft`** | N/A | N/A (`MAX_SLOTS=32`) | **1,431.06 / 2,138.78 (`799.3 ms`, `19.58 GiB`)** | **NEW (`+47.7%` agg / `+48.9%` sum vs R8 `c32`!)** |
| **`c64` `T=0.6` Agg / Sum / `max_ttft`** | N/A | N/A (`MAX_SLOTS=32`) | **1,324.38 / 1,951.38 (`801.0 ms`)** | **NEW (`+50.0%` agg / `+48.5%` sum vs R8 `c32`!)** |
| **4K Cold Prefill / Warm TTFT** | 5,856.0 / 89.4 ms | 6,034.5 / 83.1 ms | **6,010.3 (`7,138.0` raw C++) / 65.1 ms (Needle PASS)** | **`-21.7%` 4K warm TTFT!** |
| **8K Cold Prefill (Needle)** | 6,193.4 tok/s (`1.303 s`) | 6,330.1 tok/s (`1.275 s`) | **6,576.9 tok/s (`1.245 s`, Needle PASS)** | **`+3.9%` (NEW RECORD!)** |
| **16K Cold Prefill / Warm TTFT** | 6,103.6 med / 6,119.1 pk / 72.5 ms | 6,253.5 med / 6,261.9 pk / 72.3 ms | **6,371.6 med / 6,373.7 pk / 71.1 ms (3/3 PASS)** | **`+1.9%` cold, `-1.7%` warm (NEW RECORD!)** |
| **Exact Parity / 128K / APIs** | 256/256 / `0.000000` `nax16==nax64` / PASS | `0.000000` `nax128==nax64` / PASS | **`0.0000` debug==fused (48 visits) / Runtime `.metal` PASS / `128K` + Full APIs PASS** | **`ALL_PASS=True`** |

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
| `INK_MAX_SLOTS` | Auto (`64` on `>=256 GiB`, `16` on `>=96 GiB`, `4` at `128K`) | Elastic contiguous KV slot pool size (`2..64`; `c64@8K` / `c32@16K` / `c16@32K`) |
| `INK_MOE_SPLIT_GRP_MAX` | `4` | Max routes/expert routed to zero-barrier FP32 `grp4` in 3-Bucket Wave MoE (`0..4`, `M<=384`) |
| `INK_MOE_NAX128_MIN` | `3072` | Minimum `M` to dispatch 8-SG `BM=128 BK=128 LDS=136` prefill NAX MoE (`64..8192`) |
| `INK_DF2_Q4_BATCH_MIN` | `48` | Minimum `head_rows` to switch DFlash2 shortlist head to bank-free Q4 `BM=64` (`1..1024`) |
| `INK_C32_MAX_M` | `256` | Max batched verify tokens across `c17..c32` concurrent streams (`64..256`) |
| `INK_C64_MAX_M` | `384` | Max batched verify tokens across `c33..c64` concurrent streams (`128..384`) |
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

The Move 37 Rounds 4–9 optimizations in this engine build directly on open weights, research, and engineering breakthroughs shared by the local-LLM community:

- **`@LazyLocalLLM`**, **`@u1tra_instinct`**, and **`@ashxhart`** — Padded `LDS=136` `BM=128 BN=64 BK=128` 8-SG NAX MoE tiling and bank-free padded threadgroup weight staging (`smW[64][72]`) with software-pipelined DRAM prefetch across `op.run` inspiring our `ink_moe_{gu,down}_{nvfp4,mxfp8}_nax128_bk128`, `ink_gemm_nvfp4_bf16_nax_m64`, and `ink_gemm_q4_nax_m64` super-kernels (`0.000000` bit-exact).
- **`@haxlys_JH` & `@youssofal` (MTPLX `v3.1.0`)** — Target `Inkling-2-Mini-MTPLX-Optimized-Quality` hybrid NVFP4+MXFP8 checkpoint, **Native Metal Batch Replay (`c=4`)** concurrency architecture, and the **Neutral-Default Sampling Fast-Path** (keeping explicit neutral OpenAI defaults `min_p=0`, `repetition_penalty=1.0`, `logit_bias={}` on the batched GPU path with zero serialization):
  - X posts: https://x.com/haxlys_JH/status/2133843474118222162 and https://x.com/haxlys_JH/status/2133843871994159576
  - GitHub: https://github.com/youssofal/MTPLX ([`v3.1.0` release](https://github.com/youssofal/MTPLX/releases/tag/v3.1.0))
  - Hugging Face: https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality
- **`@CerebralCoding_`**, **`@ddalcu`**, and **`@ivanfioravanti`** (`mlx-serve v26.11.4`) — Pioneering Apple Silicon **DFlash2 speculative decoding + tree verification** benchmarks (`204–261 tok/s` on Inkling-2-Mini), grouped MoE tuning, far-past attention optimization, and open-source DFlash2 Metal/MLX serving integration:
  - X posts: https://x.com/CerebralCoding_/status/2126230441187213370, https://x.com/CerebralCoding_/status/2126230673660723439, and https://x.com/ddalcu/status/2126119551980949820
  - GitHub: https://github.com/CerebralCoding, https://github.com/ddalcu/mlx-serve ([`v26.11.4`](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.4), [PR `#1331`](https://github.com/ddalcu/mlx-serve/pull/1331))
- **`@VTX_727`** — Metal barrier-wave elimination insights on Inkling-2-Mini's 48-visit looped transformer ([X post](https://x.com/VTX_727/status/2129959061118468563)).
- **`@grantoverton` (TensorFold / `grant-ai`)** — Native **NVFP4 DFlash2** quantized sidecar weights (`4over6` NVFP4 + `df2-vocab-32k.u32` 32K shortlist), plus open-source Metal reference designs for calibrated general-parent DFlash2 speculative trees and SplitMix64 keyed Gumbel-Max stochastic coupling:
  - X post: https://x.com/grantoverton/status/2127855259871740181
  - GitHub: https://github.com/grantoverton/TensorFold-pr
  - Hugging Face: https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated
- **`incoai` (`Inkling-2-Mini-DFlash2`)** — Base 5-layer Block-8 DFlash2 speculative drafter checkpoint trained for Inkling-2-Mini:
  - Hugging Face: https://huggingface.co/incoai/Inkling-2-Mini-DFlash2

- **`@bleugreen` & `@jundot` (`oMLX` PR `#6203` & `#6059`)** — Exact GPU batched Top-K verification architecture that inspired our zero-RSS `ink_topk_f32_stage1`/`stage2` hybrid Metal kernels (aliasing idle `moe_mid`, 128/128 bit-exact vs CPU) and shared-cost multi-stream speculative verify-depth budgeting:
  - GitHub: https://github.com/jundot/omlx/pull/6203 and https://github.com/jundot/omlx/pull/6059
- **Tri Dao et al. (FlashAttention-2)** — Online-softmax tiled attention algorithm ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)) underlying our 2-barrier Metal 4.1 NAX Flash Banded-Sink Attention kernels.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al.** — Mathematically lossless speculative decoding / rejection sampling ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192), [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)).
- **Optimization Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT License — see [LICENSE](LICENSE).
