#pragma once
#include <algorithm>
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/sysctl.h>
#include <thread>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace ink2 {

struct ProfileStats {
    double total_ms = 0.0;
    double bank0_ms = 0.0;
    double bank1_ms = 0.0;
    double dspark_obs_ms = 0.0;
    double dspark_prop_ms = 0.0;
    uint64_t calls = 0;
    uint64_t tokens_emitted = 0;
    uint64_t draft_proposed = 0;
    uint64_t draft_accepted = 0;
    uint64_t spec_cycles = 0;
    void reset() {
        total_ms = bank0_ms = bank1_ms = dspark_obs_ms = dspark_prop_ms = 0.0;
        calls = tokens_emitted = draft_proposed = draft_accepted = spec_cycles = 0;
    }
};

struct LayerDiag {
    double l2[8] = {};
    uint32_t layer_ids[8] = {0, 5, 6, 17, 18, 30, 42, 48};
};

class Inkling2Engine {
public:
    static constexpr uint32_t MAX_SLOTS = 64;
    static constexpr uint32_t MAX_SUPPORTED_CTX = 1048576u; // Native 1M model_max_length
    static constexpr uint32_t MIN_UNIT_GLOBAL_CTX = 8192u;  // Move 37 R9/R11 Elastic Contiguous Global KV Pool
    uint32_t unit_global_ctx = 16384u; // Dynamic: 8192 for <=512K (16 GiB lazy), 16384 for 1M (32 GiB lazy, c64@16K..c1@1M!)
    uint32_t n_slots = 8;              // Dynamic: 64 on >=256 GiB, 16 on >=96 GiB, 8 on <96 GiB (stays 64 up to 1M ctx!)
    uint32_t max_global_ctx = 1048576u;// Runtime configurable via INK_MAX_CTX (4096..1048576)
    bool use_elastic_global = false;
    uint32_t global_pool_pos = 1048576u;
    uint32_t layer_kv_ring(bool is_glob) const {
        return is_glob ? (use_elastic_global ? global_pool_pos : max_global_ctx) : SWA_RING;
    }
    uint64_t layer_slot_kv_stride(bool is_glob) const {
        return is_glob
            ? (use_elastic_global ? ((uint64_t)unit_global_ctx * HD) : ((uint64_t)HKV * max_global_ctx * HD))
            : ((uint64_t)HKV * SWA_RING * HD);
    }
    static constexpr uint32_t TOPK_MAX_K = 64u;
    static constexpr uint32_t TOPK_CHUNKS = (VOCAB + 1023u) / 1024u;
    static constexpr uint32_t MAX_M = 4224; // 33 * 128 -> zero-split 4K HTTP prefill!
    static constexpr uint32_t MAX_VERIFY_B = 32;
    static constexpr uint32_t MAX_SPLITS = 64; // 80-core saturation at 64K..1M decode (identical at <=8K!)

    MMContext* ctx = nullptr;
    ModelWeights weights;
    std::unique_ptr<ergo::MetalArena> kv_arena;
    std::unique_ptr<ergo::MetalArena> scratch_arena;
    MMArgTable* at = nullptr;

    // Pipelines
    MMPipeline* p_first_touch = nullptr;
    MMPipeline* p_embed_norm = nullptr;
    MMPipeline* p_scatter_embeds = nullptr;
    MMPipeline* p_rms_norm = nullptr;
    MMPipeline* p_attn_res_mix_norm = nullptr;
    MMPipeline* p_loop_messages_norm = nullptr;
    MMPipeline* p_cross_pass_msg = nullptr;
    MMPipeline* p_ctrl_prep_mixed = nullptr;
    MMPipeline* p_ctrl_apply_norm = nullptr;
    MMPipeline* p_ctrl_apply_norm_qkv = nullptr;
    MMPipeline* p_ctrl_apply_nax = nullptr;
    MMPipeline* p_ctrl_apply_nax_m16 = nullptr;
    MMPipeline* p_ctrl_down_b16 = nullptr;
    MMPipeline* p_ctrl_mix_h = nullptr;
    MMPipeline* p_loop_attn_prep = nullptr;
    MMPipeline* p_loop_mlp_prep = nullptr;
    MMPipeline* p_ctrl_down_qkv_b16 = nullptr;
    MMPipeline* p_ctrl_mix_qkv_h = nullptr;
    MMPipeline* p_rms_norm_qkv = nullptr;
    MMPipeline* p_short_conv = nullptr;
    MMPipeline* p_dynamic_conv = nullptr;
    MMPipeline* p_sk_attn_sconv = nullptr;
    MMPipeline* p_qkv_prep = nullptr;
    MMPipeline* p_attn_decode_gqa3 = nullptr;
    MMPipeline* p_attn_merge_gate = nullptr;
    MMPipeline* p_attn_prefill_flash = nullptr;
    MMPipeline* p_attn_prefill_flash_nax = nullptr;
    MMPipeline* p_gemv_bf16_b1 = nullptr;
    MMPipeline* p_gemv_bf16_mb4 = nullptr;
    MMPipeline* p_gemv_bf16_mb58 = nullptr;
    MMPipeline* p_gemv_bf16_to_f32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m16_n32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m32_dd = nullptr;
    MMPipeline* p_gemm_bf16_nax_m64 = nullptr;
    MMPipeline* p_gemm_bf16_nax_m128_out = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk_m32 = nullptr;
    MMPipeline* p_gemm_bf16_nax_sk_m64 = nullptr;
    MMPipeline* p_sk_reduce = nullptr;
    MMPipeline* p_unembed_b1 = nullptr;
    MMPipeline* p_unembed_nax = nullptr;
    MMPipeline* p_unembed_nax_m32 = nullptr;
    MMPipeline* p_argmax_f32 = nullptr;
    MMPipeline* p_topk_stage1 = nullptr;
    MMPipeline* p_topk_stage2 = nullptr;
    MMPipeline* p_router = nullptr;
    MMPipeline* p_router_select = nullptr;
    MMPipeline* p_router_select_buckets = nullptr;
    MMPipeline* p_buckets = nullptr;
    MMPipeline* p_nax_tiles = nullptr;
    MMPipeline* p_moe_gather = nullptr;
    MMPipeline* p_moe_gu_nv_b1 = nullptr;
    MMPipeline* p_moe_dn_nv_b1 = nullptr;
    MMPipeline* p_moe_gu_nv_grp = nullptr;
    MMPipeline* p_moe_dn_nv_grp = nullptr;
    MMPipeline* p_moe_gu_nv_nax = nullptr;
    MMPipeline* p_moe_dn_nv_nax = nullptr;
    MMPipeline* p_moe_gu_mx_b1 = nullptr;
    MMPipeline* p_moe_dn_mx_b1 = nullptr;
    MMPipeline* p_moe_gu_mx_grp = nullptr;
    MMPipeline* p_moe_dn_mx_grp = nullptr;
    MMPipeline* p_moe_gu_mx_nax = nullptr;
    MMPipeline* p_moe_dn_mx_nax = nullptr;
    MMPipeline* p_moe_gu_nv_nax16 = nullptr;
    MMPipeline* p_moe_dn_nv_nax16 = nullptr;
    MMPipeline* p_moe_gu_mx_nax16 = nullptr;
    MMPipeline* p_moe_dn_mx_nax16 = nullptr;
    MMPipeline* p_moe_gu_nv_nax128 = nullptr;
    MMPipeline* p_moe_dn_nv_nax128 = nullptr;
    MMPipeline* p_moe_gu_mx_nax128 = nullptr;
    MMPipeline* p_moe_dn_mx_nax128 = nullptr;
    MMPipeline* p_router_select_sk_nax = nullptr;
    MMPipeline* p_router_select_sk_split = nullptr;
    MMPipeline* p_router_select_sk_par = nullptr;
    MMPipeline* p_moe_split_tiles_par = nullptr;
    MMPipeline* p_attn_verify_slot_gqa3 = nullptr;
    MMPipeline* p_moe_gu_nv_nax64_r10 = nullptr;
    MMPipeline* p_moe_dn_nv_nax64_r10 = nullptr;
    MMPipeline* p_moe_gu_mx_nax64_r10 = nullptr;
    MMPipeline* p_moe_dn_mx_nax64_r10 = nullptr;
    MMPipeline* p_df2_gather_head_in = nullptr;
    MMPipeline* p_gemm_q4_f32_r10_m64_bk128 = nullptr;
    MMPipeline* p_df2_attn_batch_gqa4 = nullptr;
    MMPipeline* p_attn_prefill_flash_nax_bk128 = nullptr;
    MMPipeline* p_moe_gu_nv_r10_m64 = nullptr;
    MMPipeline* p_moe_dn_nv_r10_m64 = nullptr;
    MMPipeline* p_moe_gu_mx_r10_m64 = nullptr;
    MMPipeline* p_moe_dn_mx_r10_m64 = nullptr;
    MMPipeline* p_gemm_bf16_nax_r10_m64 = nullptr;
    MMPipeline* p_rollback_conv_batch = nullptr;
    MMPipeline* p_gemm_q4_nax_m64 = nullptr;
    MMPipeline* p_df2_pack_taps_batch = nullptr;
    MMPipeline* p_df2_prep_obs_batch = nullptr;
    MMPipeline* p_router_select_tiles4 = nullptr;
    MMPipeline* p_moe_gu_nv_grp4 = nullptr;
    MMPipeline* p_moe_dn_nv_grp4 = nullptr;
    MMPipeline* p_moe_gu_mx_grp4 = nullptr;
    MMPipeline* p_moe_dn_mx_grp4 = nullptr;
    MMPipeline* p_gemv_o_sconv_b1 = nullptr;
    MMPipeline* p_gemv_o_sconv_mb = nullptr;
    MMPipeline* p_moe_combine = nullptr;
    MMPipeline* p_moe_combine_sconv = nullptr;
    MMPipeline* p_moe_combine_sconv_pf = nullptr;
    // Move 37 R4 Barrier-Wave Reduction: fused kv_sconv + qkv_prep (-48 barriers, -96 dispatches, 40-160 TGs parallel!)
    MMPipeline* p_kv_sconv_qkv_prep = nullptr;
    uint32_t fuse_mask = 1u; // bit0=kv_sconv_qkv_prep(-48 barriers, -96 dispatches)
    uint32_t moe_nax_min = 24u;
    uint32_t moe_nax16_max = 256u;
    uint32_t moe_split_grp_max = 4u;   // Move 37 R8 3-Bucket Concurrent Wave MoE: c<=4 grp4 + 5..16 nax16_db + >16 nax64_sb!
    uint32_t moe_split_nax16_max = 16u;
    uint32_t moe_nax128_min = 3072u;   // Move 37 R8 Prefill Rocket: BM=128 BN=64 BK=128 LDS=136 for M>=3072 (Pareto optimal!)
    uint32_t ctrl_nax_min_m = 17u;     // Keep exact FP32 p_ctrl_mix_{qkv_,}h for M<=16 (256/256 bit-exact AR==DFlash2!)
    uint32_t df2_q4_batch_min = 48u;   // Move 37 R8: Q4 BM=64 shortlist head for head_rows >= 48 (16x less DRAM at c32!)
    int df2_prefill_win = 512;
    // DSpark pipelines
    MMPipeline* p_dsp_fuse = nullptr;
    MMPipeline* p_dsp_init_blk = nullptr;
    MMPipeline* p_dsp_split_qkv = nullptr;
    MMPipeline* p_dsp_qkv_rope = nullptr;
    MMPipeline* p_dsp_attn = nullptr;
    MMPipeline* p_dsp_res_norm = nullptr;
    MMPipeline* p_dsp_res_norm_sk = nullptr;
    MMPipeline* p_dsp_swiglu = nullptr;
    MMPipeline* p_dsp_rnn = nullptr;
    MMPipeline* p_dsp_rnn_fast = nullptr;
    MMPipeline* p_dsp_mk_logits = nullptr;
    MMPipeline* p_dsp_mk_logits_q8 = nullptr;
    MMPipeline* p_dsp_mk_logits_q4 = nullptr;
    MMPipeline* p_dsp_mk_reduce = nullptr;
    MMPipeline* p_short_conv_prefill = nullptr;
    MMPipeline* p_dynamic_conv_prefill = nullptr;
    MMPipeline* p_dsp_rnn_fast_batch = nullptr;
    MMPipeline* p_dsp_mk_logits_q8_batch = nullptr;
    MMPipeline* p_dsp_mk_logits_q4_batch = nullptr;
    MMPipeline* p_dsp_mk_reduce_batch = nullptr;
    MMPipeline* p_dsp_mk_logits_q8_top4 = nullptr;
    MMPipeline* p_dsp_mk_logits_q4_top4 = nullptr;
    MMPipeline* p_dsp_mk_reduce_top4 = nullptr;
    MMPipeline* p_gemm_q4_nax = nullptr;
    MMPipeline* p_gemm_q4_bf16_nax = nullptr;
    MMPipeline* p_gemm_q4_nax_sk = nullptr;
    MMPipeline* p_quant_q4 = nullptr;
    // Native NVFP4 DFlash2 pipelines
    MMPipeline* p_gemm_nvfp4_bf16_nax = nullptr;
    MMPipeline* p_gemm_nvfp4_bf16_nax_m64 = nullptr;
    MMPipeline* p_gemm_nvfp4_nax_sk = nullptr;
    MMPipeline* p_df2_pack_taps = nullptr;
    MMPipeline* p_df2_norm16 = nullptr;
    MMPipeline* p_df2_embed_norm = nullptr;
    MMPipeline* p_df2_conv0 = nullptr;
    MMPipeline* p_df2_conv1_norm = nullptr;
    MMPipeline* p_df2_prep_batch = nullptr;
    MMPipeline* p_df2_attn_batch = nullptr;
    MMPipeline* p_df2_silu = nullptr;
    MMPipeline* p_df2_topk16_p1 = nullptr;
    MMPipeline* p_df2_topk16_p2 = nullptr;
    MMPipeline* p_df2_edges_nvfp4 = nullptr;

    // Separate KV & Conv caches per VISIT (0..47)
    ergo::Slice k_cache[N_VISITS];
    ergo::Slice v_cache[N_VISITS];
    ergo::Slice k_conv_st[N_VISITS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice v_conv_st[N_VISITS];    // [MAX_SLOTS, 3, 1024] F32
    ergo::Slice attn_conv_st[N_VISITS]; // [MAX_SLOTS, 3, H] F32
    ergo::Slice mlp_conv_st[N_VISITS];  // [MAX_SLOTS, 3, H] F32

    // Verify rollback windows (slot 0, up to 3 + MAX_VERIFY_B rows)
    ergo::Slice xp_k[N_VISITS];    // [11, 1024] F32
    ergo::Slice xp_v[N_VISITS];    // [11, 1024] F32
    ergo::Slice xp_attn[N_VISITS]; // [11, H] F32
    ergo::Slice xp_mlp[N_VISITS];  // [11, H] F32

    // Move 37 R9: Zero-Extra-Pass Inline Prefix Checkpoint conv snapshots (~3.8 MiB total in scratch_arena)
    ergo::Slice ckpt_k[N_VISITS];    // [3, 1024] F32
    ergo::Slice ckpt_v[N_VISITS];    // [3, 1024] F32
    ergo::Slice ckpt_attn[N_VISITS]; // [3, H] F32
    ergo::Slice ckpt_mlp[N_VISITS];  // [3, H] F32

    // Move 37 R10: Zero-RSS Deferred Post-TTFT Exact-Repeat Cache snapshots (3.66 MiB host RAM, 0.00 MiB extra KV!)
    static constexpr size_t CONV_SNAP_FLOATS = (size_t)N_VISITS * 3ull * (1024ull + 1024ull + H + H);
    std::vector<float> exact_conv_snap;
    std::vector<float> exact_step1_conv_snap;
    uint16_t last_prefill_h[H] = {};
    uint16_t exact_last_h[H] = {};
    uint32_t exact_df2_from = 0u;
    uint32_t exact_step1_df2_from = 0u;
    bool exact_snap_valid = false;
    bool exact_step1_snap_valid = false;

    // Move 37 R10: 8-Thread Persistent CPU Pool for Parallel T>0 Gumbel-Max Verify + Parallel Conv Rollback!
    struct BatchCpuPool {
        static constexpr int N_THR = 8;
        std::thread workers[N_THR];
        std::mutex mu;
        std::condition_variable cv_go, cv_done;
        std::function<void(uint32_t, uint32_t)> fn;
        uint32_t total_n = 0u;
        uint64_t gen = 0ull;
        int remaining = 0;
        bool started = false;
        bool stop = false;

        void ensure_started() {
            if (started) return;
            started = true;
            for (int t = 0; t < N_THR; ++t) {
                workers[t] = std::thread([this, t]() {
                    mm_set_qos_interactive();
                    uint64_t my_gen = 0ull;
                    while (true) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || gen > my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        uint32_t n = total_n;
                        auto job = fn;
                        lk.unlock();
                        uint32_t lo = (n * (uint32_t)t) / (uint32_t)N_THR;
                        uint32_t hi = (n * (uint32_t)(t + 1)) / (uint32_t)N_THR;
                        if (lo < hi) job(lo, hi);
                        lk.lock();
                        if (--remaining == 0) cv_done.notify_one();
                    }
                });
            }
        }
        void parallel_for(uint32_t n, std::function<void(uint32_t, uint32_t)> f) {
            if (n < 8u) { f(0u, n); return; }
            ensure_started();
            {
                std::lock_guard<std::mutex> lk(mu);
                fn = std::move(f);
                total_n = n;
                remaining = N_THR;
                ++gen;
            }
            cv_go.notify_all();
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0; });
        }
        void shutdown() {
            if (!started) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_all();
            for (int t = 0; t < N_THR; ++t) if (workers[t].joinable()) workers[t].join();
            started = false;
        }
        ~BatchCpuPool() { shutdown(); }
    } cpu_pool;

    // DSpark per-slot context KV cache & f_rnn state
    ergo::Slice dsp_ctx_k[DSP_LAYERS]; // [MAX_SLOTS, 8, 1024, 128] BF16
    ergo::Slice dsp_ctx_v[DSP_LAYERS]; // [MAX_SLOTS, 8, 1024, 128] BF16
    ergo::Slice dsp_f_rnn[MAX_SLOTS];  // [H] BF16
    // DFlash2 per-slot context KV ring ([MAX_SLOTS, 8, 2176, 128] BF16)
    ergo::Slice df2_ctx_k[DF2_LAYERS];
    ergo::Slice df2_ctx_v[DF2_LAYERS];
    uint32_t df2_from[MAX_SLOTS] = {};
    uint32_t dsp_committed[MAX_SLOTS] = {};

    // Per-slot token position, active elastic KV cap & adaptive DSpark acceptance EMA
    uint32_t slot_pos[MAX_SLOTS] = {};
    uint32_t slot_kv_limit[MAX_SLOTS] = {};
    float slot_acc_ema[MAX_SLOTS] = {};

    // Scratch buffers
    ergo::Slice h_buf;           // [MAX_M, H] BF16
    ergo::Slice entry_buf;       // [MAX_M, H] BF16 (saved entry at v=6 for Pass 2 & Pass 3 reset!)
    ergo::Slice loop_messages;   // [MAX_M, 2, H] F32
    ergo::Slice msg_4_buf;       // [MAX_M, 4, H] F32
    ergo::Slice ar_out_f32[3];   // [MAX_M, H] F32 each (raw AttnRes output before Controllers)
    ergo::Slice ctrl_mixed[3];   // [MAX_M, 2*H] BF16 each
    ergo::Slice ctrl_state[3];   // [MAX_M, 64] BF16 each
    ergo::Slice res_buf;         // [MAX_M, H] F32
    ergo::Slice norm_q;          // [MAX_M, H] BF16
    ergo::Slice norm_k;          // [MAX_M, H] BF16
    ergo::Slice norm_v;          // [MAX_M, H] BF16
    ergo::Slice blocks_buf;      // [4, MAX_M, H] F32
    ergo::Slice in_proj_out;     // [MAX_M, 8600] BF16
    ergo::Slice k_proj_out;      // [MAX_M, 1056] BF16
    ergo::Slice v_proj_out;      // [MAX_M, 1056] BF16
    ergo::Slice k_conv_out;      // [MAX_M, 1024] BF16
    ergo::Slice v_conv_out;      // [MAX_M, 1024] F32
    ergo::Slice q_buf;           // [MAX_M, 24, 128] BF16
    ergo::Slice r_buf;           // [MAX_M, 24, 16] BF16
    ergo::Slice attn_out;        // [MAX_M, 3072] BF16
    ergo::Slice o_out;           // [MAX_M, H] BF16
    ergo::Slice part_o;          // [32, 24, MAX_SPLITS, 128] F32
    ergo::Slice part_ml;         // [32, 24, MAX_SPLITS] float2
    ergo::Slice router_logits;   // [MAX_M, 128] F32
    ergo::Slice router_ids;      // [MAX_M, 8] u32
    ergo::Slice router_w;        // [MAX_M, 8] F32
    ergo::Slice sk_partial;      // [8, 16, H] F32 for Split-K NAX
    ergo::Slice nax_tiles_buf;   // [MAX_M * 8] InkNaxTile
    ergo::Slice moe_offsets;     // [129 + 128] u32
    ergo::Slice moe_sorted;      // [MAX_M, 8] u32
    ergo::Slice ind_gu;          // [3] u32
    ergo::Slice ind_down;        // [3] u32
    ergo::Slice ind_split;       // [24] u32 (7x3 indirect descriptors for 3-bucket concurrent wave MoE)
    ergo::Slice moe_mid;         // [MAX_M * 8, INTER] BF16
    ergo::Slice moe_down;        // [MAX_M * 8, H] BF16
    ergo::Slice moe_out_f32;     // [MAX_M, H] F32
    ergo::Slice logits_buf;      // [16, VOCAB] F32
    ergo::Slice argmax_buf;      // [16] u32
    ergo::Slice tok_ids_buf;     // [MAX_M] u32
    ergo::Slice row_pos_buf;     // [MAX_M] u32
    ergo::Slice row_slot_buf;    // [MAX_M] u32
    ergo::Slice capture_taps;    // [4, MAX_M, H] BF16
    ergo::Slice diag_buf;        // [8, H] BF16
    ergo::Slice rb_vptrs_buf;    // [48] InkRollbackVisitPtrs (GPU deferred conv rollback)
    uint32_t pending_rb_count = 0u;
    uint32_t pending_rb_var_xp = 0u;
    uint32_t pending_rb_slot[MAX_SLOTS] = {};
    uint32_t pending_rb_keep[MAX_SLOTS] = {};

    // DSpark scratch
    ergo::Slice dsp_ctx_mixed;   // [MAX_M, H] BF16
    ergo::Slice dsp_ctx_kv_raw;  // [MAX_M, 2048] BF16
    ergo::Slice dsp_ctx_k_tmp;   // [MAX_M, 1024] BF16
    ergo::Slice dsp_ctx_v_tmp;   // [MAX_M, 1024] BF16
    ergo::Slice dsp_anchor_emb;  // [H] BF16
    ergo::Slice dsp_x;           // [8, H] BF16
    ergo::Slice dsp_norm;        // [8, H] BF16
    ergo::Slice dsp_qkv_raw;     // [8, 5120] BF16
    ergo::Slice dsp_q;           // [8, 3072] BF16
    ergo::Slice dsp_k;           // [8, 1024] BF16
    ergo::Slice dsp_v;           // [8, 1024] BF16
    ergo::Slice dsp_attn_out;    // [8, 3072] BF16
    ergo::Slice dsp_delta;       // [8, H] BF16
    ergo::Slice dsp_gate;        // [8, DSP_INTER] BF16
    ergo::Slice dsp_up;          // [8, DSP_INTER] BF16
    ergo::Slice dsp_swiglu;      // [8, DSP_INTER] BF16
    ergo::Slice dsp_base_logits; // [7, VOCAB] F32
    ergo::Slice dsp_rnn_state;   // [256] BF16
    ergo::Slice dsp_kappa_y;     // [7, 768] F32
    ergo::Slice dsp_kappa_f;     // [768] F32
    ergo::Slice dsp_latent;      // [256] BF16
    ergo::Slice dsp_draft_toks;  // [8] u32
    ergo::Slice dsp_draft_conf;  // [8] F32 (exact top-1 softmax prob per draft step!)
    ergo::Slice dsp_grp_val;     // [1024] F32
    ergo::Slice dsp_grp_idx;     // [1024] u32
    ergo::Slice dsp_grp_sum;     // [1024] F32

    // DFlash2 scratch
    static constexpr uint32_t DF2_OBS_CHUNK = 512;
    ergo::Slice df2_taps_packed;  // [DF2_OBS_CHUNK, 4 * H] BF16
    ergo::Slice df2_fcx;          // [DF2_OBS_CHUNK, H] BF16
    ergo::Slice df2_hctx;         // [DF2_OBS_CHUNK, H] BF16
    ergo::Slice df2_kv_tmp;       // [DF2_OBS_CHUNK, 2048] BF16
    ergo::Slice df2_ids;          // [32] U32
    ergo::Slice df2_R;            // [32, H] F32
    ergo::Slice df2_x;            // [32, H] BF16
    ergo::Slice df2_xc;           // [32, H] BF16
    ergo::Slice df2_dyn;          // [32, 576] BF16
    ergo::Slice df2_qkv;          // [32, 6144] BF16
    ergo::Slice df2_q;            // [32, 4096] BF16
    ergo::Slice df2_attn_out;     // [32, 4096] BF16
    ergo::Slice df2_y;            // [32, H] BF16
    ergo::Slice df2_gu;           // [32, 2 * DF2_INTER] BF16
    ergo::Slice df2_act;          // [32, DF2_INTER] BF16
    ergo::Slice df2_head_in;      // [32, H] BF16
    ergo::Slice df2_short_logits; // [32, DF2_SHORTLIST] F32
    ergo::Slice df2_topk_tmp_v;   // [32, 256] F32
    ergo::Slice df2_topk_tmp_i;   // [32, 256] U32
    ergo::Slice df2_uv;           // [32, 16] F32
    ergo::Slice df2_ui;           // [32, 16] U32
    ergo::Slice df2_sel_h;        // [32, DF2_RANK] BF16
    ergo::Slice df2_edge_probs;   // [4, 7, 16, 16] F32
    ergo::Slice df2_edge_logits;  // [4, 7, 16, 16] F32

    bool use_q4_draft_head = true;
    bool use_df2_bf16_head = false;
    bool has_drafter() const { return weights.dflash2.loaded || weights.dspark.loaded; }
    const char* drafter_name() const {
        if (weights.dflash2.loaded) return "dflash2-nvfp4";
        if (weights.dspark.loaded)  return "dspark";
        return "none";
    }
    bool max_tree_b_overridden = false;
    bool is_ultra = false;
    bool use_q4_dspark_layers = true;
    bool use_q8_markov = true;
    bool use_q4_markov = false;   // Exact Q8 Markov wins +3.09 tok/s over Q4 Markov in A/B!
    bool use_bayes_pruner = true; // Move 37 #1: Per-Block Draft-Confidence Bayes-Optimal Depth Pruner!
    int draft_k = 7;
    int max_tree_br = 2;          // Move 37 R3/R4: BR=2 Bayes-Optimal Tree; env INK_MAX_TREE_BR=0..4 overrides
    int max_tree_b  = 8;          // Max verify batch B for tree verify (env INK_MAX_TREE_B=8..16)
    int c4_max_m    = 32;         // Max verify batch M_tot in c4 (unembed_nax_m32 reads 922 MB ONCE for M<=32! env INK_C4_MAX_M=8..32)
    int c8_max_m    = 64;         // Move 37 R7: Full BM=16 DB NAX verify budget in c5..c8 (env INK_C8_MAX_M=32..64)
    int c16_max_m   = 128;        // Move 37 R7: Full BM=16 DB NAX verify budget in c9..c16 (env INK_C16_MAX_M=48..128)
    int c32_max_m   = 256;        // Move 37 R8: Full 3-Bucket Wave MoE verify budget in c17..c32 (env INK_C32_MAX_M=64..256)
    int c64_max_m   = 512;        // Move 37 R10: Full 64x8 verify budget in c33..c64 (env INK_C64_MAX_M=128..512)
    bool use_hetero_batch = true; // Move 37 R7: Two-Regime Global-Max Heterogeneous Bayes Packing (env INK_HETERO_BATCH=0/1)
    bool use_slot_attn = true;    // Move 37 R10: Slot-Grouped 8-SG GQA-3 Verify Attention (env INK_SLOT_ATTN=0/1)
    bool use_pf_bk128  = true;    // Move 37 R10: 16.000 KiB 4-SG BK=128 NAX FlashPrefill (env INK_PF_BK128=0/1)
    bool use_pf_moe_r10 = true;   // Move 37 R10: Direct-Gather 8.5 KiB 3-TG/Core 4-SG BM=64 BK=64 MoE Prefill (env INK_PF_MOE_R10=0/1)
    int  c64_moe_r10_mode = 2;    // Move 37 R10: 0=R9 3-bkt, 2=2-bkt grp4+r10_m64_bk64 ZERO gather (env INK_C64_MOE_R10=0|2)
    bool use_bf16_r10 = true;     // Move 37 R10: Zero-Spill 4-SG 64x64 BF16 NAX GEMM (env INK_BF16_R10=0/1)
    bool use_gpu_rollback = true; // Move 37 R10: Single-dispatch GPU Deferred Batched Conv Rollback (env INK_GPU_ROLLBACK=0/1)
    bool use_ctrl_sk_r10 = true;  // Move 37 R10: Full-80C Split-K ctrl_down up to M<=2048 (env INK_CTRL_SK_R10=0/1)
    float grp_base_ms_ema  = 16.8f;
    float grp_slope_ms_ema = 1.24f;
    float nax_base_ms_ema  = 38.0f;
    float nax_slope_ms_ema = 0.42f;
    int grp_ms_warmup = 0;
    int nax_ms_warmup = 0;
    bool use_ngram  = true;       // Move 37 R9: Edit-Boundary >=10-Gram Cooldown-Bypass Escalating K=15->31->63 PLD (greedy-only, 100% lossless! env INK_NGRAM=0|1)
    std::vector<uint32_t> slot_hist[MAX_SLOTS];
    uint32_t slot_prompt_len[MAX_SLOTS] = {};
    int slot_ngram_cd[MAX_SLOTS] = {};
    int slot_ngram_streak[MAX_SLOTS] = {};
    uint64_t ngram_hits = 0, ngram_accepted = 0;
    float tree_moe_penalty_ms = 0.8f; // MoE extra-expert verify penalty when n_br >= 2 (env INK_TREE_PENALTY_MS)
    // Online self-calibrating verify latency table (ms) for B = 1..16 (exact M5 Max Wave 2A curve; one-shot auto-scales on M5 Ultra!)
    float t_verify_ema[17] = {
        0.0f,
        14.60f, 17.14f, 19.40f, 21.02f, 22.25f, 23.74f, 25.44f, 26.96f,
        28.60f, 30.25f, 31.90f, 33.63f, 35.00f, 36.36f, 37.73f, 39.10f
    };
    bool t_verify_scaled = false;
    float t_prop_ema = 2.45f;
    float prop_batch_ms_ema = 2.85f;
    float batch_base_ms_ema = 15.0f;
    float batch_per_tok_ms_ema = 1.48f;
    bool batch_ms_scaled = false;
    // Unbiased Wald's-identity / Martingale confidence calibration (ratio of EMAs, zero stopping-time bias!)
    float slot_acc_num[MAX_SLOTS] = {};
    float slot_conf_den[MAX_SLOTS] = {};
    float slot_cal[MAX_SLOTS] = {};
    struct PendingObs {
        bool valid = false;
        uint32_t slot = 0, base_pos = 0, stride_m = 0, row_off = 0, count = 0;
    } pending_obs_list[MAX_SLOTS];
    struct VarSlotLayout {
        bool enabled = false;
        uint32_t off[MAX_SLOTS]       = {};
        uint32_t cnt[MAX_SLOTS]       = {};
        uint32_t id[MAX_SLOTS]        = {};
        uint32_t start_pos[MAX_SLOTS] = {};
    };
    struct TreeVerifyLayout {
        bool enabled = false;
        uint32_t base_pos = 0;
        uint32_t anc_lo[16] = {};
        uint32_t anc_hi[16] = {};
        uint32_t conv_taps[16] = {};

        void build_from_parents(uint32_t B, const int* parent, const uint32_t* depth) {
            for (uint32_t i = 0u; i < B && i < 16u; ++i) {
                uint32_t lo = 0u, hi = 0u;
                int cur = (int)i;
                while (cur >= 0) {
                    uint32_t dk = depth[cur];
                    if (dk < 4u) lo |= ((uint32_t)cur << (dk * 8u));
                    else if (dk < 8u) hi |= ((uint32_t)cur << ((dk - 4u) * 8u));
                    cur = parent[cur];
                }
                anc_lo[i] = lo;
                anc_hi[i] = hi;
                int p1 = parent[i];
                int p2 = (p1 >= 0) ? parent[p1] : -1;
                int p3 = (p2 >= 0) ? parent[p2] : -1;
                uint32_t i2 = (p1 >= 0) ? (3u + (uint32_t)p1) : 2u;
                uint32_t i1 = (p2 >= 0) ? (3u + (uint32_t)p2) : ((p1 >= 0) ? 2u : 1u);
                uint32_t i0 = (p3 >= 0) ? (3u + (uint32_t)p3) : ((p2 >= 0) ? 2u : ((p1 >= 0) ? 1u : 0u));
                conv_taps[i] = i0 | (i1 << 8u) | (i2 << 16u);
            }
        }
    };
    struct Df2Calib {
        float slope = 1.0f;
        float bias  = 0.0f;
        void reset() { slope = 1.0f; bias = 0.0f; }
        float prob(float raw_p) const {
            float p = std::clamp(raw_p, 1e-4f, 1.0f - 1e-4f);
            float lp = std::log(p / (1.0f - p));
            float z = std::clamp(slope * lp + bias, -12.0f, 12.0f);
            return 1.0f / (1.0f + std::exp(-z));
        }
        void update(float raw_p, bool hit) {
            float p = std::clamp(raw_p, 0.01f, 0.99f);
            float lp = std::log(p / (1.0f - p));
            float q = prob(p);
            float err = (hit ? 1.0f : 0.0f) - q;
            constexpr float lr = 0.06f;
            bias  = std::clamp(bias  + lr * err - 0.002f * bias, -2.5f, 2.5f);
            slope = std::clamp(slope + lr * err * lp - 0.002f * (slope - 1.0f), 0.35f, 2.5f);
        }
    };
    Df2Calib df2_calib[MAX_SLOTS];
    uint64_t slot_seed[MAX_SLOTS] = {};
    enum GpuTopkMode { GPU_TOPK_OFF = 0, GPU_TOPK_HYBRID = 1, GPU_TOPK_ALL = 2 };
    int gpu_topk_mode = GPU_TOPK_HYBRID;
    uint32_t last_gpu_topk_k = 0u;
    uint32_t last_gpu_topk_rows = 0u;
    uint64_t seed_nonce = 1ull;
    float df2_gumbel_alpha = 1.0f;
    float df2_gumbel_beta  = 1.25f;

    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    static inline uint64_t gumbel_pos_key(uint64_t seed, uint32_t pos) {
        return splitmix64(seed ^ ((uint64_t)pos * 0xD1B54A32D192ED03ull));
    }
    static inline float gumbel_noise(uint64_t pos_key, uint32_t tok) {
        uint64_t h = splitmix64(pos_key ^ ((uint64_t)tok * 0x9E3779B97F4A7C15ull));
        double u = ((double)(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return (float)(-std::log(-std::log(u)));
    }
    void set_slot_seed(uint32_t slot, uint64_t seed) {
        if (slot < MAX_SLOTS) slot_seed[slot] = seed;
    }
    ProfileStats stats;
    std::mt19937 rng{42};

    ~Inkling2Engine() { shutdown(); }

    void shutdown() {
        cpu_pool.shutdown();
        if (!ctx) return;
        mm_residency_release(ctx);
        scratch_arena.reset();
        kv_arena.reset();
        weights.weight_arena.reset();
        weights.shared_arena.reset();
        if (at) { mm_argtable_destroy(at); at = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch); dp(p_embed_norm); dp(p_scatter_embeds); dp(p_rms_norm); dp(p_attn_res_mix_norm);
        dp(p_loop_messages_norm); dp(p_cross_pass_msg); dp(p_ctrl_prep_mixed); dp(p_ctrl_apply_norm); dp(p_ctrl_apply_norm_qkv); dp(p_ctrl_apply_nax); dp(p_ctrl_apply_nax_m16);
        dp(p_ctrl_down_b16); dp(p_ctrl_mix_h);
        dp(p_loop_attn_prep); dp(p_loop_mlp_prep); dp(p_ctrl_down_qkv_b16); dp(p_ctrl_mix_qkv_h); dp(p_rms_norm_qkv);
        dp(p_short_conv); dp(p_short_conv_prefill); dp(p_dynamic_conv); dp(p_dynamic_conv_prefill); dp(p_sk_attn_sconv); dp(p_qkv_prep);
        dp(p_attn_decode_gqa3); dp(p_attn_merge_gate); dp(p_attn_prefill_flash); dp(p_attn_prefill_flash_nax);
        dp(p_gemv_bf16_b1); dp(p_gemv_bf16_mb4); dp(p_gemv_bf16_mb58); dp(p_gemv_bf16_to_f32);
        dp(p_gemm_bf16_nax_m16); dp(p_gemm_bf16_nax_m16_n32); dp(p_gemm_bf16_nax_m32_dd); dp(p_gemm_bf16_nax_m64); dp(p_gemm_bf16_nax_m128_out);
        dp(p_gemm_bf16_nax_sk); dp(p_gemm_bf16_nax_sk_m32); dp(p_gemm_bf16_nax_sk_m64); dp(p_sk_reduce);
        dp(p_unembed_b1); dp(p_unembed_nax); dp(p_unembed_nax_m32); dp(p_argmax_f32); dp(p_topk_stage1); dp(p_topk_stage2);
        dp(p_router); dp(p_router_select); dp(p_router_select_buckets); dp(p_buckets); dp(p_nax_tiles); dp(p_moe_gather);
        dp(p_moe_gu_nv_b1); dp(p_moe_dn_nv_b1); dp(p_moe_gu_nv_grp); dp(p_moe_dn_nv_grp); dp(p_moe_gu_nv_nax); dp(p_moe_dn_nv_nax);
        dp(p_moe_gu_mx_b1); dp(p_moe_dn_mx_b1); dp(p_moe_gu_mx_grp); dp(p_moe_dn_mx_grp); dp(p_moe_gu_mx_nax); dp(p_moe_dn_mx_nax);
        dp(p_moe_gu_nv_nax16); dp(p_moe_dn_nv_nax16); dp(p_moe_gu_mx_nax16); dp(p_moe_dn_mx_nax16);
        dp(p_moe_gu_nv_nax128); dp(p_moe_dn_nv_nax128); dp(p_moe_gu_mx_nax128); dp(p_moe_dn_mx_nax128);
        dp(p_router_select_sk_nax); dp(p_router_select_sk_split); dp(p_router_select_sk_par); dp(p_moe_split_tiles_par);
        dp(p_attn_verify_slot_gqa3);
        dp(p_moe_gu_nv_nax64_r10); dp(p_moe_dn_nv_nax64_r10); dp(p_moe_gu_mx_nax64_r10); dp(p_moe_dn_mx_nax64_r10);
        dp(p_df2_gather_head_in); dp(p_gemm_q4_f32_r10_m64_bk128); dp(p_df2_attn_batch_gqa4);
        dp(p_attn_prefill_flash_nax_bk128);
        dp(p_moe_gu_nv_r10_m64); dp(p_moe_dn_nv_r10_m64); dp(p_moe_gu_mx_r10_m64); dp(p_moe_dn_mx_r10_m64);
        dp(p_gemm_bf16_nax_r10_m64); dp(p_rollback_conv_batch);
        dp(p_gemm_q4_nax_m64);
        dp(p_router_select_tiles4); dp(p_moe_gu_nv_grp4); dp(p_moe_dn_nv_grp4); dp(p_moe_gu_mx_grp4); dp(p_moe_dn_mx_grp4);
        dp(p_gemv_o_sconv_b1); dp(p_gemv_o_sconv_mb);
        dp(p_moe_combine); dp(p_moe_combine_sconv); dp(p_moe_combine_sconv_pf);
        dp(p_kv_sconv_qkv_prep);
        dp(p_dsp_fuse); dp(p_dsp_init_blk); dp(p_dsp_split_qkv); dp(p_dsp_qkv_rope);
        dp(p_dsp_attn); dp(p_dsp_res_norm); dp(p_dsp_res_norm_sk); dp(p_dsp_swiglu);
        dp(p_dsp_rnn); dp(p_dsp_rnn_fast); dp(p_dsp_rnn_fast_batch); dp(p_dsp_mk_logits); dp(p_dsp_mk_logits_q8); dp(p_dsp_mk_logits_q8_batch); dp(p_dsp_mk_logits_q4); dp(p_dsp_mk_logits_q4_batch); dp(p_dsp_mk_reduce); dp(p_dsp_mk_reduce_batch);
        dp(p_dsp_mk_logits_q8_top4); dp(p_dsp_mk_logits_q4_top4); dp(p_dsp_mk_reduce_top4);
        dp(p_gemm_q4_nax); dp(p_gemm_q4_bf16_nax); dp(p_gemm_q4_nax_sk); dp(p_quant_q4);
        dp(p_gemm_nvfp4_bf16_nax); dp(p_gemm_nvfp4_bf16_nax_m64); dp(p_gemm_nvfp4_nax_sk); dp(p_df2_pack_taps); dp(p_df2_norm16);
        dp(p_df2_embed_norm); dp(p_df2_conv0); dp(p_df2_conv1_norm); dp(p_df2_prep_batch);
        dp(p_df2_attn_batch); dp(p_df2_silu); dp(p_df2_topk16_p1); dp(p_df2_topk16_p2); dp(p_df2_edges_nvfp4);
        mm_destroy(ctx);
        ctx = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path, bool enable_dspark = true) {
        mm_set_qos_interactive();
        ctx = mm_init(metallib_path.c_str());
        if (!ctx) return false;

        MMDeviceInfo di{};
        mm_get_device_info(ctx, &di);
        fprintf(stderr, "[engine] Device: %s (%.1f GiB RAM, maxWS=%.1f GiB)\n",
                di.device_name, di.memory_size / (1024.0 * 1024.0 * 1024.0),
                di.max_recommended_working_set_size / (1024.0 * 1024.0 * 1024.0));

        auto mp = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx, name);
            if (!p) { fprintf(stderr, "[engine] FATAL: missing pipeline %s\n", name); std::abort(); }
            return p;
        };
        // Move 37 R9: Create ONLY the 2 weights-load PSOs synchronously, then overlap 4-thread parallel PSO creation
        // with weights.load() (17.87 GiB SSD read) to slash cold start from 3.02s -> ~1.9s!
        p_first_touch        = mp("gpu_first_touch_pages");
        p_quant_q4           = mp("ink_quantize_bf16_to_q4");

        struct PsoSpec { MMPipeline** dst; const char* name; };
        const PsoSpec pso_specs[] = {
            {&p_embed_norm, "ink_embed_norm"},
            {&p_scatter_embeds, "ink_scatter_embeds"},
            {&p_rms_norm, "ink_rms_norm"},
            {&p_attn_res_mix_norm, "ink_attn_res_mix_norm"},
            {&p_loop_messages_norm, "ink_loop_messages_norm"},
            {&p_cross_pass_msg, "ink_cross_pass_msg"},
            {&p_ctrl_prep_mixed, "ink_ctrl_prep_mixed"},
            {&p_ctrl_apply_norm, "ink_ctrl_apply_norm"},
            {&p_ctrl_apply_norm_qkv, "ink_ctrl_apply_norm_qkv"},
            {&p_ctrl_apply_nax, "ink_ctrl_apply_nax"},
            {&p_ctrl_apply_nax_m16, "ink_ctrl_apply_nax_m16"},
            {&p_ctrl_down_b16, "ink_ctrl_down_b16"},
            {&p_ctrl_mix_h, "ink_ctrl_mix_h"},
            {&p_loop_attn_prep, "ink_loop_attn_prep"},
            {&p_loop_mlp_prep, "ink_loop_mlp_prep"},
            {&p_ctrl_down_qkv_b16, "ink_ctrl_down_qkv_b16"},
            {&p_ctrl_mix_qkv_h, "ink_ctrl_mix_qkv_h"},
            {&p_rms_norm_qkv, "ink_rms_norm_qkv"},
            {&p_short_conv, "ink_short_conv"},
            {&p_short_conv_prefill, "ink_short_conv_prefill"},
            {&p_dynamic_conv, "ink_dynamic_conv"},
            {&p_dynamic_conv_prefill, "ink_dynamic_conv_prefill"},
            {&p_sk_attn_sconv, "ink_sk_attn_sconv"},
            {&p_qkv_prep, "ink_qkv_prep"},
            {&p_attn_decode_gqa3, "ink_attn_decode_gqa3"},
            {&p_attn_merge_gate, "ink_attn_merge_gate"},
            {&p_attn_prefill_flash, "ink_attn_prefill_flash"},
            {&p_attn_prefill_flash_nax, "ink_attn_prefill_flash_nax"},
            {&p_gemv_bf16_b1, "ink_gemv_bf16_b1"},
            {&p_gemv_bf16_mb4, "ink_gemv_bf16_mb4"},
            {&p_gemv_bf16_mb58, "ink_gemv_bf16_mb58"},
            {&p_gemv_bf16_to_f32, "ink_gemv_bf16_to_f32"},
            {&p_gemm_bf16_nax_m16, "ink_gemm_bf16_nax_m16"},
            {&p_gemm_bf16_nax_m16_n32, "ink_gemm_bf16_nax_m16_n32"},
            {&p_gemm_bf16_nax_m32_dd, "ink_gemm_bf16_nax_m32_dd"},
            {&p_gemm_bf16_nax_m64, "ink_gemm_bf16_nax_m64"},
            {&p_gemm_bf16_nax_m128_out, "ink_gemm_bf16_nax_m128_out"},
            {&p_gemm_bf16_nax_sk, "ink_gemm_bf16_nax_sk"},
            {&p_gemm_bf16_nax_sk_m32, "ink_gemm_bf16_nax_sk_m32"},
            {&p_gemm_bf16_nax_sk_m64, "ink_gemm_bf16_nax_sk_m64"},
            {&p_sk_reduce, "ink_sk_reduce"},
            {&p_unembed_b1, "ink_unembed_softcap_b1"},
            {&p_unembed_nax, "ink_unembed_softcap_nax"},
            {&p_unembed_nax_m32, "ink_unembed_softcap_nax_m32"},
            {&p_argmax_f32, "ink_argmax_f32"},
            {&p_topk_stage1, "ink_topk_f32_stage1"},
            {&p_topk_stage2, "ink_topk_f32_stage2"},
            {&p_router, "ink_router_topk8_128"},
            {&p_router_select, "ink_router_select_topk8"},
            {&p_router_select_buckets, "ink_router_select_and_buckets"},
            {&p_buckets, "ink_moe_build_buckets"},
            {&p_nax_tiles, "ink_moe_build_nax_tiles"},
            {&p_moe_gather, "ink_moe_gather_sorted"},
            {&p_moe_gu_nv_b1, "ink_moe_gu_nvfp4_b1"},
            {&p_moe_dn_nv_b1, "ink_moe_down_nvfp4_b1"},
            {&p_moe_gu_nv_grp, "ink_moe_gu_nvfp4_grouped"},
            {&p_moe_dn_nv_grp, "ink_moe_down_nvfp4_grouped"},
            {&p_moe_gu_nv_nax, "ink_moe_gu_nvfp4_nax64_sb"},
            {&p_moe_dn_nv_nax, "ink_moe_down_nvfp4_nax64_sb"},
            {&p_moe_gu_mx_b1, "ink_moe_gu_mxfp8_b1"},
            {&p_moe_dn_mx_b1, "ink_moe_down_mxfp8_b1"},
            {&p_moe_gu_mx_grp, "ink_moe_gu_mxfp8_grouped"},
            {&p_moe_dn_mx_grp, "ink_moe_down_mxfp8_grouped"},
            {&p_moe_gu_mx_nax, "ink_moe_gu_mxfp8_nax64_sb"},
            {&p_moe_dn_mx_nax, "ink_moe_down_mxfp8_nax64_sb"},
            {&p_moe_gu_nv_nax16, "ink_moe_gu_nvfp4_nax16_db"},
            {&p_moe_dn_nv_nax16, "ink_moe_down_nvfp4_nax16_db"},
            {&p_moe_gu_mx_nax16, "ink_moe_gu_mxfp8_nax16_db"},
            {&p_moe_dn_mx_nax16, "ink_moe_down_mxfp8_nax16_db"},
            {&p_moe_gu_nv_nax128, "ink_moe_gu_nvfp4_nax128_bk128"},
            {&p_moe_dn_nv_nax128, "ink_moe_down_nvfp4_nax128_bk128"},
            {&p_moe_gu_mx_nax128, "ink_moe_gu_mxfp8_nax128_bk128"},
            {&p_moe_dn_mx_nax128, "ink_moe_down_mxfp8_nax128_bk128"},
            {&p_router_select_sk_nax, "ink_router_select_sk_and_nax_tiles"},
            {&p_router_select_sk_split, "ink_router_select_sk_and_split_tiles"},
            {&p_router_select_tiles4, "ink_router_select_and_tiles4"},
            {&p_moe_gu_nv_grp4, "ink_moe_gu_nvfp4_grp4"},
            {&p_moe_dn_nv_grp4, "ink_moe_down_nvfp4_grp4"},
            {&p_moe_gu_mx_grp4, "ink_moe_gu_mxfp8_grp4"},
            {&p_moe_dn_mx_grp4, "ink_moe_down_mxfp8_grp4"},
            {&p_gemv_o_sconv_b1, "ink_gemv_bf16_o_sconv_b1"},
            {&p_gemv_o_sconv_mb, "ink_gemv_bf16_o_sconv_mb"},
            {&p_moe_combine, "ink_moe_combine_f32"},
            {&p_moe_combine_sconv, "ink_moe_combine_mlp_sconv"},
            {&p_moe_combine_sconv_pf, "ink_moe_combine_mlp_sconv_prefill"},
            {&p_kv_sconv_qkv_prep, "ink_kv_sconv_qkv_prep"},
            {&p_dsp_fuse, "ink_dspark_fuse_taps"},
            {&p_dsp_init_blk, "ink_dspark_init_block"},
            {&p_dsp_split_qkv, "ink_dspark_split_qkv"},
            {&p_dsp_qkv_rope, "ink_dspark_qkv_rope"},
            {&p_dsp_attn, "ink_dspark_attn"},
            {&p_dsp_res_norm, "ink_dspark_res_norm"},
            {&p_dsp_res_norm_sk, "ink_dspark_res_norm_sk"},
            {&p_dsp_swiglu, "ink_dspark_swiglu"},
            {&p_dsp_rnn, "ink_dspark_rnn_step"},
            {&p_dsp_rnn_fast, "ink_dspark_rnn_fast"},
            {&p_dsp_rnn_fast_batch, "ink_dspark_rnn_fast_batch"},
            {&p_dsp_mk_logits, "ink_dspark_markov_logits"},
            {&p_dsp_mk_logits_q8, "ink_dspark_markov_logits_q8"},
            {&p_dsp_mk_logits_q8_batch, "ink_dspark_markov_logits_q8_batch"},
            {&p_dsp_mk_logits_q4, "ink_dspark_markov_logits_q4"},
            {&p_dsp_mk_logits_q4_batch, "ink_dspark_markov_logits_q4_batch"},
            {&p_dsp_mk_reduce, "ink_dspark_markov_reduce"},
            {&p_dsp_mk_reduce_batch, "ink_dspark_markov_reduce_batch"},
            {&p_dsp_mk_logits_q8_top4, "ink_dspark_markov_logits_q8_top4"},
            {&p_dsp_mk_logits_q4_top4, "ink_dspark_markov_logits_q4_top4"},
            {&p_dsp_mk_reduce_top4, "ink_dspark_markov_reduce_top4"},
            {&p_gemm_q4_nax, "ink_gemm_q4_nax_m16"},
            {&p_gemm_q4_bf16_nax, "ink_gemm_q4_bf16_nax_m16"},
            {&p_gemm_q4_nax_sk, "ink_gemm_q4_nax_sk"},
            {&p_gemm_nvfp4_bf16_nax, "ink_gemm_nvfp4_bf16_nax_m16"},
            {&p_gemm_nvfp4_bf16_nax_m64, "ink_gemm_nvfp4_bf16_nax_m64"},
            {&p_gemm_nvfp4_nax_sk, "ink_gemm_nvfp4_nax_sk"},
            {&p_df2_pack_taps, "ink_df2_pack_taps"},
            {&p_gemm_q4_nax_m64, "ink_gemm_q4_nax_m64"},
            {&p_df2_pack_taps_batch, "ink_df2_pack_taps_batch"},
            {&p_df2_prep_obs_batch, "ink_df2_prep_obs_batch"},
            {&p_df2_norm16, "ink_df2_norm16"},
            {&p_df2_embed_norm, "ink_df2_embed_norm"},
            {&p_df2_conv0, "ink_df2_conv0"},
            {&p_df2_conv1_norm, "ink_df2_conv1_norm"},
            {&p_df2_prep_batch, "ink_df2_prep_batch"},
            {&p_df2_attn_batch, "ink_df2_attn_batch"},
            {&p_df2_silu, "ink_df2_silu"},
            {&p_df2_topk16_p1, "ink_df2_topk16_pass1"},
            {&p_df2_topk16_p2, "ink_df2_topk16_pass2"},
            {&p_df2_edges_nvfp4, "ink_df2_edges_nvfp4"},
            {&p_router_select_sk_par, "ink_router_select_sk_par"},
            {&p_moe_split_tiles_par, "ink_moe_split_tiles_par"},
            {&p_attn_verify_slot_gqa3, "ink_attn_verify_slot_gqa3"},
            {&p_moe_gu_nv_nax64_r10, "ink_moe_gu_nvfp4_nax64_r10"},
            {&p_moe_dn_nv_nax64_r10, "ink_moe_down_nvfp4_nax64_r10"},
            {&p_moe_gu_mx_nax64_r10, "ink_moe_gu_mxfp8_nax64_r10"},
            {&p_moe_dn_mx_nax64_r10, "ink_moe_down_mxfp8_nax64_r10"},
            {&p_df2_gather_head_in, "ink_df2_gather_head_in"},
            {&p_gemm_q4_f32_r10_m64_bk128, "ink_gemm_q4_f32_r10_m64_bk128"},
            {&p_df2_attn_batch_gqa4, "ink_df2_attn_batch_gqa4"},
            {&p_attn_prefill_flash_nax_bk128, "ink_attn_prefill_flash_nax_bk128"},
            {&p_moe_gu_nv_r10_m64, "ink_moe_gu_nvfp4_r10_m64_bk64"},
            {&p_moe_dn_nv_r10_m64, "ink_moe_down_nvfp4_r10_m64_bk64"},
            {&p_moe_gu_mx_r10_m64, "ink_moe_gu_mxfp8_r10_m64_bk64"},
            {&p_moe_dn_mx_r10_m64, "ink_moe_down_mxfp8_r10_m64_bk64"},
            {&p_gemm_bf16_nax_r10_m64, "ink_gemm_bf16_nax_r10_m64"},
            {&p_rollback_conv_batch, "ink_rollback_conv_batch"},
        };
        constexpr size_t N_PSOS = sizeof(pso_specs) / sizeof(pso_specs[0]);
        constexpr size_t N_PSO_THREADS = 4;
        std::thread pso_threads[N_PSO_THREADS];
        for (size_t ti = 0; ti < N_PSO_THREADS; ++ti) {
            pso_threads[ti] = std::thread([&, ti]() {
                for (size_t idx = ti; idx < N_PSOS; idx += N_PSO_THREADS) {
                    *(pso_specs[idx].dst) = mp(pso_specs[idx].name);
                }
            });
        }
        // Auto-detect Apple Ultra (80-core, ~2x DRAM BW): load exact M5 Ultra measured latency curve!
        {
            char brand[128] = {};
            size_t blen = sizeof(brand);
            if (sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0) == 0 && std::strstr(brand, "Ultra")) {
                is_ultra = true;
                max_tree_br = 2;
                max_tree_b  = 8; // B<=8 stays on fast FP32 gemv_mb58 (256/256 exact AR parity); T>0 auto-expands to 12!
                tree_moe_penalty_ms = 0.8f;
                use_df2_bf16_head = true; // 144 MiB BF16 32K head = 0.145ms on 990 GB/s M5 Ultra (+12.3 agg tok/s on c4!)
                const float ultra_ver[17] = {
                    0.0f,
                    12.44f, 13.85f, 15.46f, 16.58f, 17.64f, 18.45f, 19.33f, 20.16f,
                    21.60f, 23.00f, 24.40f, 25.82f, 26.70f, 27.55f, 28.40f, 29.23f
                };
                for (int bi = 0; bi <= 16; ++bi) t_verify_ema[bi] = ultra_ver[bi];
                t_prop_ema = 1.60f;
                prop_batch_ms_ema = 2.00f;
                batch_base_ms_ema = 12.40f;
                batch_per_tok_ms_ema = 1.02f;
                moe_nax_min      = 24u; // Move 37 R7 M5 Ultra 80C A/B winner (24 beats 20 & 33 across c4/c8/c16!)
                grp_base_ms_ema  = 10.5f;
                grp_slope_ms_ema = 0.72f;
                nax_base_ms_ema  = 30.0f;
                nax_slope_ms_ema = 0.115f;
                c8_max_m         = 64;
                c16_max_m        = 128;
                c32_max_m        = 256;
                c64_max_m        = 512;
            }
        }
        if (const char* e = std::getenv("INK_MAX_TREE_BR")) max_tree_br = std::clamp(std::atoi(e), 0, 4);
        if (const char* e = std::getenv("INK_MAX_TREE_B")) {
            max_tree_b = std::clamp(std::atoi(e), 8, 16);
            max_tree_b_overridden = true;
        }
        if (const char* e = std::getenv("INK_DF2_GUMBEL_ALPHA")) df2_gumbel_alpha = std::clamp((float)std::atof(e), 0.0f, 2.0f);
        if (const char* e = std::getenv("INK_DF2_GUMBEL_BETA"))  df2_gumbel_beta  = std::clamp((float)std::atof(e), 0.2f, 5.0f);
        if (const char* e = std::getenv("INK_C4_MAX_M"))      c4_max_m    = std::clamp(std::atoi(e), 8, 32);
        if (const char* e = std::getenv("INK_C8_MAX_M"))      c8_max_m    = std::clamp(std::atoi(e), 32, 64);
        if (const char* e = std::getenv("INK_C16_MAX_M"))     c16_max_m   = std::clamp(std::atoi(e), 48, 128);
        if (const char* e = std::getenv("INK_C32_MAX_M"))     c32_max_m   = std::clamp(std::atoi(e), 64, 256);
        if (const char* e = std::getenv("INK_C64_MAX_M"))     c64_max_m   = std::clamp(std::atoi(e), 128, 512);
        if (const char* e = std::getenv("INK_HETERO_BATCH"))  use_hetero_batch = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_SLOT_ATTN"))     use_slot_attn    = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_PF_BK128"))      use_pf_bk128     = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_PF_MOE_R10"))    use_pf_moe_r10   = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_C64_MOE_R10"))   c64_moe_r10_mode = std::clamp(std::atoi(e), 0, 2);
        if (const char* e = std::getenv("INK_BF16_R10"))      use_bf16_r10     = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_GPU_ROLLBACK"))  use_gpu_rollback = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_CTRL_SK_R10"))   use_ctrl_sk_r10  = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_DF2_PREFILL_WIN")) df2_prefill_win = std::clamp(std::atoi(e), 64, (int)(DF2_WIN + DF2_BLOCK));
        if (const char* e = std::getenv("INK_NAX_BASE_MS"))   nax_base_ms_ema  = std::clamp((float)std::atof(e), 10.0f, 90.0f);
        if (const char* e = std::getenv("INK_NAX_SLOPE_MS"))  nax_slope_ms_ema = std::clamp((float)std::atof(e), 0.05f, 1.5f);
        if (const char* e = std::getenv("INK_NGRAM"))         use_ngram   = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_TREE_PENALTY_MS")) tree_moe_penalty_ms = std::clamp((float)std::atof(e), 0.0f, 10.0f);
        if (const char* e = std::getenv("INK_FUSE_BARRIERS")) fuse_mask = (uint32_t)std::atoi(e);
        if (const char* e = std::getenv("INK_MOE_NAX_MIN"))   moe_nax_min = (uint32_t)std::clamp(std::atoi(e), 9, 65);
        if (const char* e = std::getenv("INK_MOE_NAX_MIN_M")) moe_nax_min = (uint32_t)std::clamp(std::atoi(e), 9, 65);
        if (const char* e = std::getenv("INK_MOE_SPLIT_GRP_MAX")) moe_split_grp_max = (uint32_t)std::clamp(std::atoi(e), 0, 4);
        if (const char* e = std::getenv("INK_MOE_NAX128_MIN"))    moe_nax128_min    = (uint32_t)std::clamp(std::atoi(e), 64, 8192);
        if (const char* e = std::getenv("INK_CTRL_NAX_MIN_M"))    ctrl_nax_min_m    = (uint32_t)std::clamp(std::atoi(e), 2, 65);
        if (const char* e = std::getenv("INK_DF2_Q4_BATCH_MIN"))  df2_q4_batch_min  = (uint32_t)std::clamp(std::atoi(e), 1, 1024);
        if (const char* e = std::getenv("INK_DF2_BF16_HEAD")) use_df2_bf16_head = (std::atoi(e) != 0);
        if (const char* e = std::getenv("INK_NO_BAYES_PRUNER")) use_bayes_pruner = (std::atoi(e) == 0);
        max_global_ctx = (di.memory_size >= (256ull << 30))
            ? MAX_SUPPORTED_CTX
            : ((di.memory_size >= (96ull << 30)) ? 262144u : 65536u);
        if (const char* e = std::getenv("INK_MAX_CTX")) {
            uint32_t req_ctx = (uint32_t)std::clamp(std::atoi(e), 4096, (int)MAX_SUPPORTED_CTX);
            max_global_ctx = ((req_ctx + 1023u) / 1024u) * 1024u;
        }
        n_slots = (di.memory_size >= (256ull << 30)) ? MAX_SLOTS : ((di.memory_size >= (96ull << 30)) ? 16u : 8u);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            slot_acc_ema[s]  = 0.65f;
            slot_acc_num[s]  = 3.0f;
            slot_conf_den[s] = 3.1f;
            slot_cal[s]      = 0.97f;
            slot_kv_limit[s] = max_global_ctx;
            slot_seed[s]     = splitmix64(0x123456789ABCDEF0ull + (uint64_t)s * 0x9E3779B97F4A7C15ull);
        }
        if (const char* e = std::getenv("INK_MAX_SLOTS")) {
            n_slots = (uint32_t)std::clamp(std::atoi(e), 2, (int)MAX_SLOTS);
        }
        if (const char* e = std::getenv("INK_GPU_TOPK_MODE")) {
            if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) gpu_topk_mode = GPU_TOPK_OFF;
            else if (std::strcmp(e, "all") == 0 || std::strcmp(e, "2") == 0) gpu_topk_mode = GPU_TOPK_ALL;
            else gpu_topk_mode = GPU_TOPK_HYBRID;
        }
        use_elastic_global = (n_slots >= 2u);
        uint32_t min_unit = (max_global_ctx + n_slots - 1u) / n_slots;
        min_unit = std::max(MIN_UNIT_GLOBAL_CTX, ((min_unit + 1023u) / 1024u) * 1024u);
        unit_global_ctx = min_unit;
        global_pool_pos = use_elastic_global ? (n_slots * unit_global_ctx) : max_global_ctx;

        at = mm_argtable_create(ctx, 20);

        auto t0 = std::chrono::steady_clock::now();
        bool w_ok = weights.load(ctx, model_dir, enable_dspark, p_first_touch, p_quant_q4);
        for (size_t ti = 0; ti < N_PSO_THREADS; ++ti) {
            if (pso_threads[ti].joinable()) pso_threads[ti].join();
        }
        if (!w_ok) return false;
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Weights + %zu PSOs loaded in %.2fs (max_ctx=%u, slots=%u, elastic_kv=%d, unit_ctx=%u, pool_pos=%u)\n",
                N_PSOS + 2u, load_s, max_global_ctx, n_slots, (int)use_elastic_global, unit_global_ctx, global_pool_pos);

        // Allocate KV cache & conv states for all 48 visits (Move 37 R9/R11 Elastic Contiguous Global KV Pool!)
        // On UltraFusion (M5 Ultra), keep 3-row recurrent conv states in GPU-first-touched scratch_arena for dual-die striping,
        // while keeping large KV + verify xp_* lazy in kv_arena (flat ~18.5-19.1 GiB cold RSS even at 1M ctx!).
        size_t glob_kv_bytes = 8u * 2u * HKV * (use_elastic_global ? (size_t)global_pool_pos : (size_t)n_slots * max_global_ctx) * HD * 2ull;
        size_t per_slot_fixed = (weights.dflash2.loaded ? 936ull : 904ull) << 20;
        size_t kv_hint = glob_kv_bytes + (size_t)n_slots * per_slot_fixed;
        kv_arena = std::make_unique<ergo::MetalArena>(ctx, ergo::MetalArena::SLAB_SIZE, kv_hint, false, false);
        size_t sc_conv_bytes = is_ultra ? ((size_t)N_VISITS * n_slots * 3u * (2048u + 2u * H) * 4ull) : 0ull;
        size_t sc_hint = (weights.dflash2.loaded ? (2100ull << 20) : (2160ull << 20)) + sc_conv_bytes;
        scratch_arena = std::make_unique<ergo::MetalArena>(ctx, 4ull << 30, sc_hint, false, false);
        ergo::MetalArena* conv_arena = is_ultra ? scratch_arena.get() : kv_arena.get();
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            uint32_t l = VISIT_ORDER[v];
            bool is_glob = weights.layers[l].is_global;
            uint32_t ring = layer_kv_ring(is_glob);
            size_t kv_bytes = (size_t)((is_glob && use_elastic_global) ? 1u : n_slots) * HKV * ring * HD * 2ull;
            k_cache[v]      = kv_arena->alloc(kv_bytes);
            v_cache[v]      = kv_arena->alloc(kv_bytes);
            k_conv_st[v]    = conv_arena->alloc((size_t)n_slots * 3u * 1024u * 4ull);
            v_conv_st[v]    = conv_arena->alloc((size_t)n_slots * 3u * 1024u * 4ull);
            attn_conv_st[v] = conv_arena->alloc((size_t)n_slots * 3u * H * 4ull);
            mlp_conv_st[v]  = conv_arena->alloc((size_t)n_slots * 3u * H * 4ull);
            xp_k[v]         = kv_arena->alloc((size_t)n_slots * (3u + MAX_VERIFY_B) * 1024u * 4ull);
            xp_v[v]         = kv_arena->alloc((size_t)n_slots * (3u + MAX_VERIFY_B) * 1024u * 4ull);
            xp_attn[v]      = kv_arena->alloc((size_t)n_slots * (3u + MAX_VERIFY_B) * H * 4ull);
            xp_mlp[v]       = kv_arena->alloc((size_t)n_slots * (3u + MAX_VERIFY_B) * H * 4ull);
            ckpt_k[v]       = scratch_arena->alloc(3ull * 1024ull * 4ull);
            ckpt_v[v]       = scratch_arena->alloc(3ull * 1024ull * 4ull);
            ckpt_attn[v]    = scratch_arena->alloc(3ull * H * 4ull);
            ckpt_mlp[v]     = scratch_arena->alloc(3ull * H * 4ull);
        }
        if (weights.dflash2.loaded) {
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                size_t dkv_b = (size_t)n_slots * DF2_HKV * DF2_RING * DF2_HD * 2ull;
                df2_ctx_k[dl] = kv_arena->alloc(dkv_b);
                df2_ctx_v[dl] = kv_arena->alloc(dkv_b);
            }
        } else {
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                size_t dkv_b = (size_t)n_slots * HKV * SWA_WIN * HD * 2ull;
                dsp_ctx_k[dl] = kv_arena->alloc(dkv_b);
                dsp_ctx_v[dl] = kv_arena->alloc(dkv_b);
            }
            for (uint32_t s = 0; s < n_slots; ++s) {
                dsp_f_rnn[s] = kv_arena->alloc((size_t)H * 2ull);
            }
        }

        // Allocate remaining scratch buffers in eager GPU-first-touched scratch_arena!
        h_buf          = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        entry_buf      = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        loop_messages  = scratch_arena->alloc((size_t)MAX_M * 2u * H * 4ull);
        msg_4_buf      = scratch_arena->alloc((size_t)MAX_M * 4u * H * 4ull);
        for (uint32_t ci = 0; ci < 3u; ++ci) {
            ar_out_f32[ci] = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
            ctrl_mixed[ci] = scratch_arena->alloc((size_t)MAX_M * 2u * H * 2ull);
            ctrl_state[ci] = scratch_arena->alloc((size_t)MAX_M * GATE_RANK * 2ull);
        }
        res_buf        = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
        norm_q         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        norm_k         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        norm_v         = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        blocks_buf     = scratch_arena->alloc((size_t)4u * MAX_M * H * 4ull);
        in_proj_out    = scratch_arena->alloc((size_t)MAX_M * 8600ull * 2ull);
        k_proj_out     = scratch_arena->alloc((size_t)MAX_M * 1056ull * 2ull);
        v_proj_out     = scratch_arena->alloc((size_t)MAX_M * 1056ull * 2ull);
        k_conv_out     = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
        v_conv_out     = scratch_arena->alloc((size_t)MAX_M * 1024ull * 4ull);
        q_buf          = scratch_arena->alloc((size_t)MAX_M * 3072ull * 2ull);
        r_buf          = scratch_arena->alloc((size_t)MAX_M * 384ull * 2ull);
        attn_out       = scratch_arena->alloc((size_t)MAX_M * 3072ull * 2ull);
        o_out          = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
        part_o         = scratch_arena->alloc((size_t)32u * HQ * MAX_SPLITS * HD * 4ull);
        part_ml        = scratch_arena->alloc((size_t)32u * HQ * MAX_SPLITS * 8ull);
        router_logits  = scratch_arena->alloc((size_t)MAX_M * N_EXPERTS * 4ull);
        router_ids     = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        router_w       = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        sk_partial     = scratch_arena->alloc(8ull * 512ull * H * 4ull);
        nax_tiles_buf  = scratch_arena->alloc((size_t)MAX_M * TOP_K * 12ull);
        moe_offsets    = scratch_arena->alloc((size_t)(129u + 128u) * 4ull);
        moe_sorted     = scratch_arena->alloc((size_t)MAX_M * TOP_K * 4ull);
        ind_gu         = scratch_arena->alloc(16ull);
        ind_down       = scratch_arena->alloc(16ull);
        ind_split      = scratch_arena->alloc(128ull);
        moe_mid        = scratch_arena->alloc((size_t)MAX_M * TOP_K * INTER * 2ull);
        moe_down       = scratch_arena->alloc((size_t)MAX_M * TOP_K * H * 2ull);
        moe_out_f32    = scratch_arena->alloc((size_t)MAX_M * H * 4ull);
        logits_buf     = scratch_arena->alloc((size_t)512u * VOCAB * 4ull);
        argmax_buf     = scratch_arena->alloc(2048ull);
        tok_ids_buf    = scratch_arena->alloc((size_t)MAX_M * 4ull);
        row_pos_buf    = scratch_arena->alloc((size_t)MAX_M * 4ull);
        row_slot_buf   = scratch_arena->alloc((size_t)MAX_M * 4ull);
        capture_taps   = scratch_arena->alloc((size_t)DSP_N_TAPS * MAX_M * H * 2ull);
        diag_buf       = scratch_arena->alloc((size_t)8u * H * 2ull);
        rb_vptrs_buf   = scratch_arena->alloc((size_t)N_VISITS * 64ull);

        if (weights.dflash2.loaded) {
            df2_taps_packed  = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * 4u * H * 2ull);
            df2_fcx          = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * H * 2ull);
            df2_hctx         = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * H * 2ull);
            df2_kv_tmp       = scratch_arena->alloc((size_t)DF2_OBS_CHUNK * 2048ull * 2ull);
            df2_ids          = scratch_arena->alloc(512ull * 4ull);
            df2_R            = scratch_arena->alloc(512ull * H * 4ull);
            df2_x            = scratch_arena->alloc(512ull * H * 2ull);
            df2_xc           = scratch_arena->alloc(512ull * H * 2ull);
            df2_dyn          = scratch_arena->alloc(512ull * 576ull * 2ull);
            df2_qkv          = scratch_arena->alloc(512ull * 6144ull * 2ull);
            df2_q            = scratch_arena->alloc(512ull * 4096ull * 2ull);
            df2_attn_out     = scratch_arena->alloc(512ull * 4096ull * 2ull);
            df2_y            = scratch_arena->alloc(512ull * H * 2ull);
            df2_gu           = scratch_arena->alloc(512ull * 2u * DF2_INTER * 2ull);
            df2_act          = scratch_arena->alloc(512ull * DF2_INTER * 2ull);
            df2_head_in      = scratch_arena->alloc(512ull * H * 2ull);
            df2_short_logits = scratch_arena->alloc(512ull * DF2_SHORTLIST * 4ull);
            df2_topk_tmp_v   = scratch_arena->alloc(512ull * 256ull * 4ull);
            df2_topk_tmp_i   = scratch_arena->alloc(512ull * 256ull * 4ull);
            df2_uv           = scratch_arena->alloc(512ull * 16ull * 4ull);
            df2_ui           = scratch_arena->alloc(512ull * 16ull * 4ull);
            df2_sel_h        = scratch_arena->alloc(512ull * DF2_RANK * 2ull);
            df2_edge_probs   = scratch_arena->alloc(64ull * 7ull * 16ull * 16ull * 4ull);
            df2_edge_logits  = scratch_arena->alloc(64ull * 7ull * 16ull * 16ull * 4ull);
            t_prop_ema = 1.25f;
            prop_batch_ms_ema = 1.45f;
        } else {
            dsp_ctx_mixed  = scratch_arena->alloc((size_t)MAX_M * H * 2ull);
            dsp_ctx_kv_raw = scratch_arena->alloc((size_t)MAX_M * 2048ull * 2ull);
            dsp_ctx_k_tmp  = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
            dsp_ctx_v_tmp  = scratch_arena->alloc((size_t)MAX_M * 1024ull * 2ull);
            dsp_anchor_emb = scratch_arena->alloc((size_t)MAX_SLOTS * H * 2ull);
            dsp_x          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * H * 2ull);
            dsp_norm       = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * H * 2ull);
            dsp_qkv_raw    = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 5120ull * 2ull);
            dsp_q          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 3072ull * 2ull);
            dsp_k          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 1024ull * 2ull);
            dsp_v          = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 1024ull * 2ull);
            dsp_attn_out   = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * 3072ull * 2ull);
            dsp_delta      = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * H * 2ull);
            dsp_gate       = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * DSP_INTER * 2ull);
            dsp_up         = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * DSP_INTER * 2ull);
            dsp_swiglu     = scratch_arena->alloc((size_t)MAX_SLOTS * 8u * DSP_INTER * 2ull);
            dsp_base_logits= logits_buf; // Zero-waste aliasing (205 MiB saved; DSpark propose & verify are strictly sequential!)
            dsp_rnn_state  = scratch_arena->alloc((size_t)MAX_SLOTS * DSP_RANK * 2ull);
            dsp_kappa_y    = scratch_arena->alloc((size_t)MAX_SLOTS * 8ull * 768ull * 4ull);
            dsp_kappa_f    = scratch_arena->alloc((size_t)MAX_SLOTS * 768ull * 4ull);
            dsp_latent     = scratch_arena->alloc((size_t)MAX_SLOTS * DSP_RANK * 2ull);
            dsp_draft_toks = scratch_arena->alloc((size_t)MAX_SLOTS * 32ull);
            dsp_draft_conf = scratch_arena->alloc((size_t)MAX_SLOTS * 32ull);
            dsp_grp_val    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
            dsp_grp_idx    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
            dsp_grp_sum    = scratch_arena->alloc((size_t)MAX_SLOTS * 1024ull * 4ull);
        }

        scratch_arena->commit_and_first_touch(p_first_touch); // Eager scratch (zero first-prefill page-fault stall!) + lazy kv_arena!
        {
            struct RbVP { uint64_t kd, ks, vd, vs, ad, as, md, ms; };
            auto* vp = (RbVP*)rb_vptrs_buf.cpu_ptr;
            for (uint32_t v = 0u; v < N_VISITS; ++v) {
                vp[v] = { k_conv_st[v].gpu_addr, xp_k[v].gpu_addr,
                          v_conv_st[v].gpu_addr, xp_v[v].gpu_addr,
                          attn_conv_st[v].gpu_addr, xp_attn[v].gpu_addr,
                          mlp_conv_st[v].gpu_addr, xp_mlp[v].gpu_addr };
            }
        }
        fprintf(stderr, "[engine] Arenas: kv=%.2f/%.2f GiB, scratch=%.2f/%.2f GiB\n",
                (double)kv_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)scratch_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)scratch_arena->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0));
        for (uint32_t s = 0; s < n_slots; ++s) reset_slot(s);
        return true;
    }

    void reset_slot(uint32_t slot) {
        if (slot >= n_slots) return;
        flush_pending_conv_rollbacks();
        pending_obs_list[slot].valid = false;
        slot_pos[slot] = 0;
        slot_kv_limit[slot] = max_global_ctx;
        slot_acc_ema[slot] = 0.65f;
        slot_acc_num[slot] = 3.0f;
        slot_conf_den[slot] = 3.1f;
        slot_cal[slot] = 0.97f;
        dsp_committed[slot] = 0;
        df2_from[slot] = 0;
        df2_calib[slot].reset();
        slot_hist[slot].clear();
        slot_prompt_len[slot] = 0u;
        slot_ngram_cd[slot] = 0;
        slot_ngram_streak[slot] = 0;
        slot_seed[slot] = splitmix64(++seed_nonce ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ ((uint64_t)slot << 32));
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memset((float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 0, 3u * 1024u * 4u);
            std::memset((float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     0, 3u * H * 4u);
            std::memset((float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     0, 3u * H * 4u);
        }
        if (!weights.dflash2.loaded) std::memset(dsp_f_rnn[slot].cpu_ptr, 0, H * 2u);
    }

    // GPU-Accelerated Active-Window Slot Copy (copies ONLY active SWA-1024 wrapped ring + global prefix + convs + DSpark KV!)
    // Replaces 838 MB single-thread CPU memcpy (~200 ms) with single-CB GPU copy (~0.8 ms = 250x faster!)
    void copy_slot_state(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
        if (src_slot == dst_slot || src_slot >= n_slots || dst_slot >= n_slots) return;
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = prefix_len;
        df2_from[dst_slot] = df2_from[src_slot];
        df2_calib[dst_slot].reset();
        slot_seed[dst_slot] = splitmix64(++seed_nonce ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ ((uint64_t)dst_slot << 32));

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            uint32_t l = VISIT_ORDER[v];
            bool is_glob = weights.layers[l].is_global;
            uint32_t ring = layer_kv_ring(is_glob);
            uint64_t s_stride = layer_slot_kv_stride(is_glob);
            if (prefix_len > 0u) {
                if (is_glob) {
                    uint32_t copy_n = std::min(prefix_len, max_global_ctx);
                    size_t nbytes = (size_t)copy_n * HD * 2ull;
                    for (uint32_t kh = 0; kh < HKV; ++kh) {
                        size_t src_b = ((size_t)src_slot * s_stride + (size_t)kh * ring * HD) * 2ull;
                        size_t dst_b = ((size_t)dst_slot * s_stride + (size_t)kh * ring * HD) * 2ull;
                        mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_b, k_cache[v].buf, k_cache[v].offset + dst_b, nbytes);
                        mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_b, v_cache[v].buf, v_cache[v].offset + dst_b, nbytes);
                    }
                } else {
                    // Copy ONLY active wrapped SWA window [max(0, prefix_len - SWA_WIN) .. prefix_len - 1]
                    uint32_t win = std::min(prefix_len, SWA_WIN);
                    uint32_t lo = (prefix_len > SWA_WIN) ? ((prefix_len - SWA_WIN) % SWA_RING) : 0u;
                    uint32_t n1 = std::min(win, SWA_RING - lo);
                    uint32_t n2 = win - n1;
                    size_t b1 = (size_t)n1 * HD * 2ull;
                    size_t b2 = (size_t)n2 * HD * 2ull;
                    size_t lo_b = (size_t)lo * HD * 2ull;
                    for (uint32_t kh = 0; kh < HKV; ++kh) {
                        size_t src_h = ((size_t)src_slot * s_stride + (size_t)kh * SWA_RING * HD) * 2ull;
                        size_t dst_h = ((size_t)dst_slot * s_stride + (size_t)kh * SWA_RING * HD) * 2ull;
                        mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_h + lo_b, k_cache[v].buf, k_cache[v].offset + dst_h + lo_b, b1);
                        mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_h + lo_b, v_cache[v].buf, v_cache[v].offset + dst_h + lo_b, b1);
                        if (n2 > 0u) {
                            mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_h, k_cache[v].buf, k_cache[v].offset + dst_h, b2);
                            mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_h, v_cache[v].buf, v_cache[v].offset + dst_h, b2);
                        }
                    }
                }
            }
            size_t kv_csz = 3ull * 1024ull * 4ull;
            size_t h_csz  = 3ull * H * 4ull;
            mm_enc_copy_buf(ctx, k_conv_st[v].buf,    k_conv_st[v].offset    + src_slot * kv_csz, k_conv_st[v].buf,    k_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, v_conv_st[v].buf,    v_conv_st[v].offset    + src_slot * kv_csz, v_conv_st[v].buf,    v_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, attn_conv_st[v].buf, attn_conv_st[v].offset + src_slot * h_csz,  attn_conv_st[v].buf, attn_conv_st[v].offset + dst_slot * h_csz,  h_csz);
            mm_enc_copy_buf(ctx, mlp_conv_st[v].buf,  mlp_conv_st[v].offset  + src_slot * h_csz,  mlp_conv_st[v].buf,  mlp_conv_st[v].offset  + dst_slot * h_csz,  h_csz);
        }
        if (weights.dflash2.loaded) {
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                size_t sz = (size_t)DF2_HKV * DF2_RING * DF2_HD * 2ull;
                mm_enc_copy_buf(ctx, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + src_slot * sz, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + dst_slot * sz, sz);
                mm_enc_copy_buf(ctx, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + src_slot * sz, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + dst_slot * sz, sz);
            }
        } else {
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                size_t sz = (size_t)HKV * SWA_WIN * HD * 2ull;
                mm_enc_copy_buf(ctx, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + src_slot * sz, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + dst_slot * sz, sz);
                mm_enc_copy_buf(ctx, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + src_slot * sz, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + dst_slot * sz, sz);
            }
            mm_enc_copy_buf(ctx, dsp_f_rnn[src_slot].buf, dsp_f_rnn[src_slot].offset, dsp_f_rnn[dst_slot].buf, dsp_f_rnn[dst_slot].offset, (size_t)H * 2ull);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        if (prefix_len > 0u && !slot_hist[src_slot].empty()) {
            size_t ncopy = std::min<size_t>(slot_hist[src_slot].size(), prefix_len);
            slot_hist[dst_slot].assign(slot_hist[src_slot].begin(), slot_hist[src_slot].begin() + ncopy);
        } else {
            slot_hist[dst_slot].clear();
        }
        slot_prompt_len[dst_slot] = prefix_len;
        slot_ngram_cd[dst_slot] = 0;
        slot_ngram_streak[dst_slot] = 0;
    }

    // Move 37 R9: Zero-Extra-Pass Inline Prefix Checkpoint Commit (0-ULP bit-exact!)
    // Copies [0..prefix_len-1] KV from src_slot + inline-captured 48-visit ckpt_* conv states -> dst_slot AFTER token 0 is streamed!
    void commit_prefix_checkpoint(uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_len) {
        if (src_slot == dst_slot || src_slot >= n_slots || dst_slot >= n_slots || prefix_len == 0u) return;
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        slot_pos[dst_slot] = prefix_len;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = prefix_len;
        df2_from[dst_slot] = (prefix_len > DF2_WIN) ? (prefix_len - DF2_WIN) : 0u;
        df2_calib[dst_slot].reset();
        slot_seed[dst_slot] = splitmix64(++seed_nonce ^ (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ ((uint64_t)dst_slot << 32));

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            uint32_t l = VISIT_ORDER[v];
            bool is_glob = weights.layers[l].is_global;
            uint32_t ring = layer_kv_ring(is_glob);
            uint64_t s_stride = layer_slot_kv_stride(is_glob);
            if (is_glob) {
                uint32_t copy_n = std::min(prefix_len, max_global_ctx);
                size_t nbytes = (size_t)copy_n * HD * 2ull;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t src_b = ((size_t)src_slot * s_stride + (size_t)kh * ring * HD) * 2ull;
                    size_t dst_b = ((size_t)dst_slot * s_stride + (size_t)kh * ring * HD) * 2ull;
                    mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_b, k_cache[v].buf, k_cache[v].offset + dst_b, nbytes);
                    mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_b, v_cache[v].buf, v_cache[v].offset + dst_b, nbytes);
                }
            } else {
                uint32_t win = std::min(prefix_len, SWA_WIN);
                uint32_t lo = (prefix_len > SWA_WIN) ? ((prefix_len - SWA_WIN) % SWA_RING) : 0u;
                uint32_t n1 = std::min(win, SWA_RING - lo);
                uint32_t n2 = win - n1;
                size_t b1 = (size_t)n1 * HD * 2ull;
                size_t b2 = (size_t)n2 * HD * 2ull;
                size_t lo_b = (size_t)lo * HD * 2ull;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t src_h = ((size_t)src_slot * s_stride + (size_t)kh * SWA_RING * HD) * 2ull;
                    size_t dst_h = ((size_t)dst_slot * s_stride + (size_t)kh * SWA_RING * HD) * 2ull;
                    mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_h + lo_b, k_cache[v].buf, k_cache[v].offset + dst_h + lo_b, b1);
                    mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_h + lo_b, v_cache[v].buf, v_cache[v].offset + dst_h + lo_b, b1);
                    if (n2 > 0u) {
                        mm_enc_copy_buf(ctx, k_cache[v].buf, k_cache[v].offset + src_h, k_cache[v].buf, k_cache[v].offset + dst_h, b2);
                        mm_enc_copy_buf(ctx, v_cache[v].buf, v_cache[v].offset + src_h, v_cache[v].buf, v_cache[v].offset + dst_h, b2);
                    }
                }
            }
            size_t kv_csz = 3ull * 1024ull * 4ull;
            size_t h_csz  = 3ull * H * 4ull;
            mm_enc_copy_buf(ctx, ckpt_k[v].buf,    ckpt_k[v].offset,    k_conv_st[v].buf,    k_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, ckpt_v[v].buf,    ckpt_v[v].offset,    v_conv_st[v].buf,    v_conv_st[v].offset    + dst_slot * kv_csz, kv_csz);
            mm_enc_copy_buf(ctx, ckpt_attn[v].buf, ckpt_attn[v].offset, attn_conv_st[v].buf, attn_conv_st[v].offset + dst_slot * h_csz,  h_csz);
            mm_enc_copy_buf(ctx, ckpt_mlp[v].buf,  ckpt_mlp[v].offset,  mlp_conv_st[v].buf,  mlp_conv_st[v].offset  + dst_slot * h_csz,  h_csz);
        }
        if (weights.dflash2.loaded) {
            for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                size_t sz = (size_t)DF2_HKV * DF2_RING * DF2_HD * 2ull;
                mm_enc_copy_buf(ctx, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + src_slot * sz, df2_ctx_k[dl].buf, df2_ctx_k[dl].offset + dst_slot * sz, sz);
                mm_enc_copy_buf(ctx, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + src_slot * sz, df2_ctx_v[dl].buf, df2_ctx_v[dl].offset + dst_slot * sz, sz);
            }
        } else {
            for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                size_t sz = (size_t)HKV * SWA_WIN * HD * 2ull;
                mm_enc_copy_buf(ctx, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + src_slot * sz, dsp_ctx_k[dl].buf, dsp_ctx_k[dl].offset + dst_slot * sz, sz);
                mm_enc_copy_buf(ctx, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + src_slot * sz, dsp_ctx_v[dl].buf, dsp_ctx_v[dl].offset + dst_slot * sz, sz);
            }
            mm_enc_copy_buf(ctx, dsp_f_rnn[src_slot].buf, dsp_f_rnn[src_slot].offset, dsp_f_rnn[dst_slot].buf, dsp_f_rnn[dst_slot].offset, (size_t)H * 2ull);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        if (!slot_hist[src_slot].empty()) {
            size_t ncopy = std::min<size_t>(slot_hist[src_slot].size(), prefix_len);
            slot_hist[dst_slot].assign(slot_hist[src_slot].begin(), slot_hist[src_slot].begin() + ncopy);
        } else {
            slot_hist[dst_slot].clear();
        }
        slot_prompt_len[dst_slot] = prefix_len;
        slot_ngram_cd[dst_slot] = 0;
        slot_ngram_streak[dst_slot] = 0;
    }

    // Move 37 R10: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache (3.66 MiB conv + 4.6 KiB final_h -> <1.5 ms warm TTFT!)
    void save_exact_snapshot(uint32_t slot) {
        if (slot >= n_slots) return;
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        if (exact_conv_snap.size() != CONV_SNAP_FLOATS) exact_conv_snap.resize(CONV_SNAP_FLOATS);
        float* dst = exact_conv_snap.data();
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy(dst, (const float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u); dst += 3u * 1024u;
            std::memcpy(dst, (const float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u); dst += 3u * 1024u;
            std::memcpy(dst, (const float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     3u * H * 4u);     dst += 3u * H;
            std::memcpy(dst, (const float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     3u * H * 4u);     dst += 3u * H;
        }
        std::memcpy(exact_last_h, last_prefill_h, sizeof(exact_last_h));
        exact_df2_from = df2_from[slot];
        exact_snap_valid = true;
        exact_step1_snap_valid = false;
    }

    // Move 37 R10: Post-Step-1 Greedy Exact Snapshot (captures exact conv state AFTER Token-0 + Step-1 visible tokens -> <1.5 ms visible TTFT!)
    void save_exact_step1_snapshot(uint32_t slot) {
        if (slot >= n_slots) return;
        flush_pending_conv_rollbacks();
        flush_pending_observe();
        if (exact_step1_conv_snap.size() != CONV_SNAP_FLOATS) exact_step1_conv_snap.resize(CONV_SNAP_FLOATS);
        float* dst = exact_step1_conv_snap.data();
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy(dst, (const float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u); dst += 3u * 1024u;
            std::memcpy(dst, (const float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u); dst += 3u * 1024u;
            std::memcpy(dst, (const float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     3u * H * 4u);     dst += 3u * H;
            std::memcpy(dst, (const float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     3u * H * 4u);     dst += 3u * H;
        }
        exact_step1_df2_from = df2_from[slot];
        exact_step1_snap_valid = true;
    }

    void restore_exact_step1_conv_only(uint32_t dst_slot, uint32_t step1_pos, bool df2_ok,
                                       const std::vector<uint32_t>& pids, const std::vector<uint32_t>& step1_toks) {
        if (dst_slot >= n_slots || !exact_step1_snap_valid) return;
        flush_pending_conv_rollbacks();
        pending_obs_list[dst_slot].valid = false;
        slot_pos[dst_slot] = step1_pos;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = step1_pos;
        df2_from[dst_slot] = df2_ok ? exact_step1_df2_from : step1_pos;
        df2_calib[dst_slot].reset();
        const float* src = exact_step1_conv_snap.data();
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, src, 3u * 1024u * 4u); src += 3u * 1024u;
            std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, src, 3u * 1024u * 4u); src += 3u * 1024u;
            std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)dst_slot * 3u * H,     src, 3u * H * 4u);     src += 3u * H;
            std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)dst_slot * 3u * H,     src, 3u * H * 4u);     src += 3u * H;
        }
        slot_hist[dst_slot].clear();
        hist_append(dst_slot, pids.data(), (uint32_t)pids.size());
        slot_prompt_len[dst_slot] = (uint32_t)slot_hist[dst_slot].size();
        if (!step1_toks.empty()) hist_append(dst_slot, step1_toks.data(), (uint32_t)step1_toks.size());
        slot_ngram_cd[dst_slot] = 0;
        slot_ngram_streak[dst_slot] = 0;
    }

    void restore_exact_conv_only(uint32_t dst_slot, uint32_t plen, bool df2_ok, const std::vector<uint32_t>& pids) {
        if (dst_slot >= n_slots || !exact_snap_valid) return;
        flush_pending_conv_rollbacks();
        pending_obs_list[dst_slot].valid = false;
        slot_pos[dst_slot] = plen;
        slot_acc_ema[dst_slot] = 0.65f;
        slot_acc_num[dst_slot] = 3.0f;
        slot_conf_den[dst_slot] = 3.1f;
        slot_cal[dst_slot] = 0.97f;
        dsp_committed[dst_slot] = plen;
        df2_from[dst_slot] = df2_ok ? exact_df2_from : plen;
        df2_calib[dst_slot].reset();
        const float* src = exact_conv_snap.data();
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, src, 3u * 1024u * 4u); src += 3u * 1024u;
            std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)dst_slot * 3u * 1024u, src, 3u * 1024u * 4u); src += 3u * 1024u;
            std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)dst_slot * 3u * H,     src, 3u * H * 4u);     src += 3u * H;
            std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)dst_slot * 3u * H,     src, 3u * H * 4u);     src += 3u * H;
        }
        slot_hist[dst_slot].clear();
        hist_append(dst_slot, pids.data(), (uint32_t)pids.size());
        slot_prompt_len[dst_slot] = (uint32_t)slot_hist[dst_slot].size();
        slot_ngram_cd[dst_slot] = 0;
        slot_ngram_streak[dst_slot] = 0;
    }

    void copy_slot_state_exact(uint32_t src_slot, uint32_t dst_slot, uint32_t plen, bool df2_ok, const std::vector<uint32_t>& pids) {
        if (src_slot != dst_slot) {
            copy_slot_state(src_slot, dst_slot, plen);
        }
        restore_exact_conv_only(dst_slot, plen, df2_ok, pids);
    }

    // Runs ONLY 1-row unembed (~1.0 ms) on saved exact_last_h for 100% bit-exact T>0 exact-repeat sampling!
    uint32_t sample_from_exact_h(uint32_t slot, uint32_t last_pos, float temperature, float top_p, int top_k) {
        std::memcpy(norm_q.cpu_ptr, exact_last_h, (size_t)H * 2ull);
        uint32_t gtk = pick_gpu_topk(temperature, top_k, 1u);
        last_gpu_topk_k = 0u;
        last_gpu_topk_rows = 0u;
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        InkGemmParams gp{1u, VOCAB, H, 1u};
        uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
        mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
        mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
        mm_argtable_set_addr(at, 2, logits_buf.gpu_addr);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_argtable(ctx, at);
        mm_enc_set_pipeline(ctx, p_unembed_nax);
        mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, 1, 1, 128, 1, 1);
        mm_enc_barrier(ctx);
        if (gtk > 0u && gtk <= TOPK_MAX_K && gpu_topk_mode != GPU_TOPK_OFF) {
            InkTopkParams tkp{1u, VOCAB, gtk, TOPK_CHUNKS};
            uint64_t ptk = mm_push_constants(ctx, &tkp, sizeof(tkp));
            mm_enc_set_pipeline(ctx, p_topk_stage1);
            mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, moe_mid.gpu_addr + TOPK_PV_OFF);
            mm_argtable_set_addr(at, 2, moe_mid.gpu_addr + TOPK_PI_OFF);
            mm_argtable_set_addr(at, 3, ptk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, TOPK_CHUNKS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_topk_stage2);
            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr + TOPK_PV_OFF);
            mm_argtable_set_addr(at, 1, moe_mid.gpu_addr + TOPK_PI_OFF);
            mm_argtable_set_addr(at, 2, moe_mid.gpu_addr + TOPK_OV_OFF);
            mm_argtable_set_addr(at, 3, moe_mid.gpu_addr + TOPK_OI_OFF);
            mm_argtable_set_addr(at, 4, argmax_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, ptk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            last_gpu_topk_k = gtk;
            last_gpu_topk_rows = 1u;
        } else {
            InkArgmaxParams ap{1u, VOCAB};
            uint64_t paa = mm_push_constants(ctx, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx, p_argmax_f32);
            mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, argmax_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, paa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        uint32_t first = (weights.dflash2.loaded && temperature > 0.0f)
            ? sample_row_gumbel(0, last_pos, temperature, top_p, top_k, slot_seed[slot])
            : sample_row(0, temperature, top_p, top_k);
        return first;
    }

    void hist_append(uint32_t slot, const uint32_t* toks, uint32_t n) {
        if (slot >= n_slots || n == 0u) return;
        auto& hv = slot_hist[slot];
        if (n >= 16384u) {
            hv.assign(toks + (n - 16384u), toks + n);
            return;
        }
        hv.insert(hv.end(), toks, toks + n);
        if (hv.size() > 20480u) {
            hv.erase(hv.begin(), hv.begin() + (hv.size() - 16384u));
        }
    }

    // Move 37 R9: Longest-Suffix-Match (16->12->10->8-gram) Prompt-Lookup Drafter with Prompt-Region Priority!
    // Greedy-only, 100% lossless exact verify; returns matched n-gram length in *out_match_n and prompt-region flag in *out_from_prompt.
    uint32_t try_ngram_lookup(uint32_t slot, uint32_t anchor_tok, uint32_t max_k, uint32_t* out_drafts,
                              uint32_t* out_match_n = nullptr, uint32_t min_n = 8u, bool* out_from_prompt = nullptr) const {
        if (out_match_n) *out_match_n = 0u;
        if (out_from_prompt) *out_from_prompt = false;
        if (slot >= n_slots) return 0u;
        const auto& hv = slot_hist[slot];
        if (hv.size() < 16u) return 0u;
        const uint32_t* p = hv.data();
        static constexpr size_t NS[4] = {16u, 12u, 10u, 8u};
        for (size_t ni = 0u; ni < 4u; ++ni) {
            const size_t N = NS[ni];
            if (N < min_n || hv.size() < N + 8u) continue;
            uint32_t key[16];
            size_t search_lim = 0u;
            if (hv.back() == anchor_tok) {
                for (size_t i = 0; i < N; ++i) key[i] = hv[hv.size() - N + i];
                search_lim = hv.size() - N;
            } else {
                for (size_t i = 0; i + 1 < N; ++i) key[i] = hv[hv.size() - (N - 1) + i];
                key[N - 1] = anchor_tok;
                search_lim = hv.size() - (N - 1);
            }
            const uint32_t k_last = key[N - 1];
            const uint32_t k_prev = key[N - 2];
            size_t min_start = (search_lim > 16384u) ? (search_lim - 16384u) : 0u;
            // Prefer prompt-region matches first (prevents matching earlier partial generations before verbatim source!)
            size_t prompt_lim = std::min<size_t>(search_lim, (size_t)slot_prompt_len[slot]);
            auto scan_range = [&](size_t hi, size_t lo, bool is_pr) -> uint32_t {
                for (size_t pos = hi; pos-- > lo + N; ) {
                    if (p[pos] == k_last && p[pos - 1] == k_prev) {
                        bool ok = true;
                        for (size_t j = 0; j + 2 < N; ++j) {
                            if (p[pos - (N - 1) + j] != key[j]) { ok = false; break; }
                        }
                        if (ok) {
                            size_t avail = hi - pos;
                            if (avail >= 4u) {
                                uint32_t cnt = (uint32_t)std::min<size_t>(avail, max_k);
                                for (uint32_t i = 0; i < cnt; ++i) out_drafts[i] = p[pos + 1u + i];
                                if (out_match_n) *out_match_n = (uint32_t)N;
                                if (out_from_prompt) *out_from_prompt = is_pr;
                                return cnt;
                            }
                        }
                    }
                }
                return 0u;
            };
            if (prompt_lim > min_start + N) {
                uint32_t cnt = scan_range(prompt_lim, min_start, true);
                if (cnt >= 4u) return cnt;
            }
            uint32_t cnt = scan_range(search_lim, min_start, false);
            if (cnt >= 4u) return cnt;
        }
        return 0u;
    }

    struct InkRollbackBatchParams {
        uint32_t n_rb, var_xp, _p0, _p1;
        uint32_t slot[64], keep[64];
    };

    void queue_conv_rollback(uint32_t slot, uint32_t accepted, uint32_t n_drafts, bool var_xp) {
        uint32_t rejected = n_drafts - accepted;
        if (rejected == 0u) return;
        uint32_t vx = var_xp ? 1u : 0u;
        if (pending_rb_count > 0u && pending_rb_var_xp != vx) flush_pending_conv_rollbacks();
        if (pending_rb_count >= MAX_SLOTS) flush_pending_conv_rollbacks();
        pending_rb_var_xp = vx;
        pending_rb_slot[pending_rb_count] = slot;
        pending_rb_keep[pending_rb_count] = accepted + 1u;
        pending_rb_count++;
    }

    void encode_pending_conv_rollbacks() {
        if (pending_rb_count == 0u || !p_rollback_conv_batch) return;
        InkRollbackBatchParams rp{pending_rb_count, pending_rb_var_xp, 0u, 0u, {}, {}};
        for (uint32_t i = 0u; i < pending_rb_count; ++i) {
            rp.slot[i] = pending_rb_slot[i];
            rp.keep[i] = pending_rb_keep[i];
        }
        uint64_t prp = mm_push_constants(ctx, &rp, sizeof(rp));
        mm_enc_set_pipeline(ctx, p_rollback_conv_batch);
        mm_argtable_set_addr(at, 0, rb_vptrs_buf.gpu_addr);
        mm_argtable_set_addr(at, 1, prp);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, pending_rb_count, N_VISITS, 1, 256, 1, 1);
        pending_rb_count = 0u;
    }

    void flush_pending_conv_rollbacks() {
        if (pending_rb_count == 0u) return;
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        encode_pending_conv_rollbacks();
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
    }

    void rollback_slot_conv(uint32_t slot, uint32_t accepted, uint32_t n_drafts, bool var_xp = false) {
        flush_pending_conv_rollbacks();
        uint32_t rejected = n_drafts - accepted;
        if (rejected == 0) return;
        slot_pos[slot] -= rejected;
        uint32_t keep = accepted + 1u;
        size_t xp_base = var_xp ? ((size_t)slot * 11u) : 0ull;
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, (float*)xp_k[v].cpu_ptr    + (xp_base + keep) * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, (float*)xp_v[v].cpu_ptr    + (xp_base + keep) * 1024u, 3u * 1024u * 4u);
            std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     (float*)xp_attn[v].cpu_ptr + (xp_base + keep) * H,     3u * H * 4u);
            std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     (float*)xp_mlp[v].cpu_ptr  + (xp_base + keep) * H,     3u * H * 4u);
        }
    }

    // Bit-exact general-parent speculative tree conv commit + unified-memory KV/taps compaction (<0.02 ms, zero extra GPU CB!)
    // kept_rows[0..n_kept-1] is strictly increasing in topological order with kept_rows[0] == 0.
    void commit_general_tree_state(uint32_t slot, uint32_t p0, uint32_t B, const uint32_t* kept_rows, uint32_t n_kept) {
        flush_pending_conv_rollbacks();
        uint32_t idx[3];
        if (n_kept <= 1u)      { idx[0] = 1u; idx[1] = 2u; idx[2] = 3u + kept_rows[0]; }
        else if (n_kept == 2u) { idx[0] = 2u; idx[1] = 3u + kept_rows[0]; idx[2] = 3u + kept_rows[1]; }
        else                   { idx[0] = 3u + kept_rows[n_kept - 3u]; idx[1] = 3u + kept_rows[n_kept - 2u]; idx[2] = 3u + kept_rows[n_kept - 1u]; }

        bool need_compact = false;
        for (uint32_t i = 1u; i < n_kept; ++i) {
            if (kept_rows[i] != i) { need_compact = true; break; }
        }

        for (uint32_t v = 0; v < N_VISITS; ++v) {
            float* kc = (float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u;
            float* vc = (float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u;
            float* ac = (float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H;
            float* mc = (float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H;
            const float* xk = (const float*)xp_k[v].cpu_ptr;
            const float* xv = (const float*)xp_v[v].cpu_ptr;
            const float* xa = (const float*)xp_attn[v].cpu_ptr;
            const float* xm = (const float*)xp_mlp[v].cpu_ptr;
            for (uint32_t j = 0; j < 3u; ++j) {
                std::memcpy(kc + j * 1024u, xk + (size_t)idx[j] * 1024u, 1024u * 4u);
                std::memcpy(vc + j * 1024u, xv + (size_t)idx[j] * 1024u, 1024u * 4u);
                std::memcpy(ac + j * H,     xa + (size_t)idx[j] * H,     H * 4u);
                std::memcpy(mc + j * H,     xm + (size_t)idx[j] * H,     H * 4u);
            }
            if (need_compact) {
                const bool is_glob = weights.layers[VISIT_ORDER[v]].is_global;
                const uint32_t ring = layer_kv_ring(is_glob);
                const size_t slot_off = (size_t)slot * layer_slot_kv_stride(is_glob);
                uint16_t* kbuf = (uint16_t*)k_cache[v].cpu_ptr + slot_off;
                uint16_t* vbuf = (uint16_t*)v_cache[v].cpu_ptr + slot_off;
                for (uint32_t kh = 0; kh < HKV; ++kh) {
                    size_t hoff = (size_t)kh * ring * HD;
                    for (uint32_t i = 1u; i < n_kept; ++i) {
                        if (kept_rows[i] == i) continue;
                        uint32_t sp = p0 + kept_rows[i];
                        uint32_t dp = p0 + i;
                        uint32_t si = is_glob ? sp : (sp % ring);
                        uint32_t di = is_glob ? dp : (dp % ring);
                        std::memcpy(kbuf + hoff + (size_t)di * HD, kbuf + hoff + (size_t)si * HD, HD * 2u);
                        std::memcpy(vbuf + hoff + (size_t)di * HD, vbuf + hoff + (size_t)si * HD, HD * 2u);
                    }
                }
            }
        }
        if (need_compact) {
            uint16_t* ct = (uint16_t*)capture_taps.cpu_ptr;
            for (uint32_t ti = 0; ti < DSP_N_TAPS; ++ti) {
                size_t tbase = (size_t)ti * B * H;
                for (uint32_t i = 1u; i < n_kept; ++i) {
                    if (kept_rows[i] == i) continue;
                    std::memcpy(ct + tbase + (size_t)i * H, ct + tbase + (size_t)kept_rows[i] * H, (size_t)H * 2u);
                }
            }
        }
    }

    void get_top5(uint32_t row_idx, uint32_t out_ids[5], float out_vals[5]) const {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        for (int k = 0; k < 5; ++k) { out_ids[k] = 0; out_vals[k] = -1e30f; }
        for (uint32_t i = 0; i < VOCAB; ++i) {
            float v = lg[i];
            if (v > out_vals[4]) {
                int pos = 4;
                while (pos > 0 && v > out_vals[pos - 1]) {
                    out_vals[pos] = out_vals[pos - 1];
                    out_ids[pos]  = out_ids[pos - 1];
                    --pos;
                }
                out_vals[pos] = v;
                out_ids[pos]  = i;
            }
        }
    }

private:
    struct InkEmbedParams { uint32_t rows, H; };
    struct InkNormParams { uint32_t rows, H, in_is_f32, out_is_f32; };
    struct InkARParams { uint32_t rows, n_blocks, rows_stride, n_queries, H, save_hn_slot, partial_is_f32, flags; };
    struct InkLoopParams { uint32_t rows, msg_idx, rows_stride, _pad; };
    struct InkConvParams {
        uint32_t L, C, x_stride, x_col_off, flags, state_stride, n_slots, rows_per_slot;
        uint32_t slot_off[64], slot_cnt[64], slot_id[64];
        uint32_t tree_taps[16];
    };
    struct InkPrepParams {
        uint32_t rows, in_stride, r_col_off, kv_ring;
        uint32_t is_global, log_floor;
        float log_alpha;
        uint32_t tree_base_pos;
        uint64_t slot_kv_stride;
    };
    struct InkAttnParams {
        uint32_t rows, in_stride, gate_col_off, sink_col_off;
        uint32_t kv_ring, window, num_splits, tree_base_pos;
        uint32_t tree_enabled, _pad;
        uint64_t slot_kv_stride;
        uint32_t tree_anc_lo[16], tree_anc_hi[16];
    };
    struct InkSlotAttnParams {
        uint32_t n_slots, in_stride, gate_col_off, sink_col_off;
        uint32_t kv_ring, window;
        uint64_t slot_kv_stride;
        uint32_t slot_off[64], slot_cnt[64], slot_id[64], slot_p0[64];
    };
    struct InkFlashParams {
        uint32_t L, start_pos, in_stride, gate_col_off;
        uint32_t sink_col_off, kv_ring, window, _pad;
        uint64_t slot_kv_off;
    };
    static_assert(offsetof(InkPrepParams, slot_kv_stride) == 32, "InkPrepParams ABI mismatch");
    static_assert(offsetof(InkAttnParams, slot_kv_stride) == 40, "InkAttnParams ABI mismatch");
    static_assert(offsetof(InkSlotAttnParams, slot_kv_stride) == 24, "InkSlotAttnParams ABI mismatch");
    static_assert(offsetof(InkFlashParams, slot_kv_off) == 32, "InkFlashParams ABI mismatch");
    struct InkGemmParams { uint32_t M, N, K, flags; };
    struct InkArgmaxParams { uint32_t M, V; };
    struct InkTopkParams { uint32_t B, V, K, chunks; };
    struct InkRouteParams { uint32_t M, H, E, top_k; float route_scale; };
    struct InkFusedRouteBucketParams { uint32_t M, SK, grid_x_gu, grid_x_down; float route_scale; };
    struct InkSplitRouteParams {
        uint32_t M, SK, grp_max, nax16_max;
        uint32_t gx_grp_gu, gx_grp_dn, gx_nax_gu, gx_nax_dn, gx_gather;
        float route_scale;
    };
    struct InkBucketParams { uint32_t num_routes, num_experts, grid_x_gu, grid_x_down; };
    struct InkNaxBucketParams { uint32_t num_routes, grid_x_gu, grid_x_down, _pad; };
    struct InkMoeParams { uint32_t M, N, K, top_k; };
    struct InkDsparkFuseParams { uint32_t count, stride_m, row_off, n_taps; };
    struct InkDsparkSplitParams { uint32_t rows, mode; };
    struct InkDsparkQkvParams { uint32_t rows, base_pos, kv_ring, mode, batched_blk; uint32_t slot_base_pos[64]; };
    struct InkDsparkAttnParams { uint32_t block_size, committed, kv_ring, window, n_slots; uint32_t slot_committed[64], slot_phys[64]; };
    struct InkElemParams { uint32_t count, H; };
    struct InkMarkovRnnParams { uint32_t step, use_buf_tok, tok_id, _pad; };
    struct InkMarkovLogitsParams { uint32_t V, step, n_groups, _pad; };
    struct InkQ4Params { uint32_t M, N, K, _pad; };
    struct InkFusedQkvPrepParams {
        uint32_t rows, in_stride, r_col_off, k_stride;
        uint32_t k_col_off, v_stride, v_col_off, kv_ring;
        uint32_t flags, log_floor;
        float log_alpha;
        uint32_t tree_base_pos;
        uint32_t n_slots, rows_per_slot;
        uint64_t slot_kv_stride;
        uint32_t slot_off[64], slot_cnt[64], slot_id[64];
        uint32_t tree_taps[16];
    };
    static_assert(offsetof(InkFusedQkvPrepParams, slot_kv_stride) == 56, "InkFusedQkvPrepParams ABI mismatch");
    struct InkNvfp4Params {
        uint32_t M, N, K, split1, split2, sk;
        float s2_0, s2_1, s2_2;
        uint32_t _pad;
    };
    struct InkDf2PackParams { uint32_t count, stride_m, row_off, _pad; };
    struct InkDf2ConvParams { uint32_t rows, width, block, groups, sk, _pad0, _pad1, _pad2; };
    struct InkDf2PrepParams {
        uint32_t rows_per_blk, heads, kv_heads, stride, q_off, k_off, v_off, ring, n_blocks;
        float eps, theta;
        uint32_t _pad;
        uint32_t blk_pos[64], blk_slot[64];
    };
    struct InkDf2AttnParams {
        uint32_t n_blocks, window, ring, _pad;
        uint32_t blk_anchor[64], blk_from[64], blk_slot[64];
    };
    struct InkDf2TopkParams { uint32_t n, chunks, _pad0, _pad1; };
    struct InkDf2EdgesParams {
        uint32_t n_blocks, n_drafts, vocab;
        float softcap, pred_s2, succ_s2;
        uint32_t _pad0, _pad1;
        uint32_t anchor_tok[64];
    };

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K, bool allow_sk = true) {
        InkGemmParams gp{M, N, K, 0};
        uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
        mm_argtable_set_addr(at, 0, x_addr);
        mm_argtable_set_addr(at, 1, w_addr);
        mm_argtable_set_addr(at, 2, y_addr);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_argtable(ctx, at);
        if (M == 1u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_b1);
            mm_enc_dispatch_tg(ctx, (N >= 2048u) ? ((N + 15u) >> 4) : ((N + 7u) >> 3), 1, 1, 128, 1, 1);
        } else if (M <= 4u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_mb4);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (M <= 8u) {
            mm_enc_set_pipeline(ctx, p_gemv_bf16_mb58);
            mm_enc_dispatch_tg(ctx, (N + 3u) >> 2, 1, 1, 128, 1, 1);
        } else if (M <= 16u) {
            if (allow_sk && N <= 2304u && K >= 2304u) {
                uint32_t SK = (N <= 1024u) ? 4u : 2u;
                InkGemmParams skp{M, N, K, SK};
                uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk);
                mm_argtable_set_addr(at, 0, x_addr);
                mm_argtable_set_addr(at, 1, w_addr);
                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 3, psk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, (M + 15u) >> 4, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkGemmParams rp{M, N, SK, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_sk_reduce);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, y_addr);
                mm_argtable_set_addr(at, 2, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (M * N + 255u) >> 8, 1, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m16_n32);
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, (M + 15u) >> 4, 1, 128, 1, 1);
            }
        } else if (M <= 32u) {
            mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m32_dd);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (use_bf16_r10 && p_gemm_bf16_nax_r10_m64) {
            mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_r10_m64);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m64);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
        }
    }

    void encode_visit(uint32_t v, uint32_t M, uint32_t n_slots_in, uint32_t rows_per_slot,
                      uint32_t base_slot, bool is_prefill, uint32_t prefill_start_pos,
                      bool save_xp, bool capture_dspark, bool capture_diag, uint32_t max_pos_in_batch,
                      const VarSlotLayout* var_lay = nullptr, const TreeVerifyLayout* tree_lay = nullptr,
                      uint32_t ckpt_local = 0u) {
        const uint32_t l = VISIT_ORDER[v];
        const auto& lw = weights.layers[l];
        const bool is_boundary = (l % ATTN_RES_BLOCK == 0u);
        const uint32_t blocks_in = (l + ATTN_RES_BLOCK - 1u) / ATTN_RES_BLOCK;
        const bool use_ctrl = (v >= 18u && v < 42u); // Passes 2 & 3 of L6..17
        const bool var_mode = (var_lay != nullptr && var_lay->enabled);
        const bool tree_mode = (!var_mode && tree_lay != nullptr && tree_lay->enabled);
        const bool par_conv = (!var_mode && !save_xp && n_slots_in == 1u && rows_per_slot >= 64u);
        const bool do_ckpt  = (par_conv && ckpt_local > 0u && ckpt_local <= rows_per_slot);
        const bool do_ckpt_seq = (!par_conv && !var_mode && n_slots_in == 1u && ckpt_local > 0u && ckpt_local <= rows_per_slot && rows_per_slot <= 64u);
        if (do_ckpt_seq) save_xp = true;
        const bool use_flash_pf = (is_prefill && !var_mode && (M >= 64u || (M >= 16u && prefill_start_pos < 1024u)));
        const bool fuse_qkv = ((fuse_mask & 1u) != 0u && !par_conv && (M <= 63u || (var_mode && !save_xp && M <= 512u)));
        auto make_cp = [&](uint32_t C, uint32_t x_stride, uint32_t x_col_off, uint32_t flags) -> InkConvParams {
            InkConvParams cp{var_mode ? M : rows_per_slot, C, x_stride, x_col_off,
                             flags | (var_mode ? 32u : 0u) | (tree_mode ? 64u : 0u), 3u * C, n_slots_in, rows_per_slot,
                             {}, {}, {}, {}};
            for (uint32_t i = 0; i < MAX_SLOTS; ++i) cp.slot_id[i] = i;
            if (do_ckpt) cp.slot_off[0] = ckpt_local;
            if (var_mode) {
                for (uint32_t i = 0; i < n_slots_in; ++i) {
                    cp.slot_off[i] = var_lay->off[i];
                    cp.slot_cnt[i] = var_lay->cnt[i];
                    cp.slot_id[i]  = var_lay->id[i];
                }
            } else if (tree_mode) {
                for (uint32_t i = 0; i < 16u; ++i) cp.tree_taps[i] = tree_lay->conv_taps[i];
            }
            return cp;
        };

        // Drafter tap capture BEFORE loop reset: {5, 23, 41} (after 5, 23, 41 visits -> target_layer_ids [5,23,41,48])!
        if (capture_dspark) {
            for (uint32_t ti = 0; ti < 3u; ++ti) {
                if (DSP_TAPS[ti] == v) {
                    mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset,
                                    capture_taps.buf, capture_taps.offset + (size_t)ti * M * H * 2ull,
                                    (size_t)M * H * 2ull);
                }
            }
        }

        // Loop pass transitions at l == LOOP_START (v = 6, 18, 30)
        if (l == LOOP_START) {
            if (v == LOOP_START) {
                mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset, entry_buf.buf, entry_buf.offset, (size_t)M * H * 2ull);
            } else {
                InkLoopParams lp{M, 0u, M, 0u};
                uint64_t pa = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_loop_messages_norm);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, loop_messages.gpu_addr);
                mm_argtable_set_addr(at, 3, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
                mm_enc_copy_buf(ctx, entry_buf.buf, entry_buf.offset, h_buf.buf, h_buf.offset, (size_t)M * H * 2ull);
                mm_enc_barrier(ctx);
            }
        }
        // Layer diagnostic capture
        if (capture_diag) {
            static constexpr uint32_t dvids[7] = {0, 5, 6, 17, 18, 30, 42};
            for (uint32_t di = 0; di < 7u; ++di) {
                if (dvids[di] == v) {
                    mm_enc_copy_buf(ctx, h_buf.buf, h_buf.offset + (size_t)(M - 1u) * H * 2ull,
                                    diag_buf.buf, diag_buf.offset + (size_t)di * H * 2ull,
                                    (size_t)H * 2ull);
                }
            }
        }

        // 0 & 1. Attention input AttnRes (+ Fused Wave 2B Controllers on Passes 2 & 3) + RMSNorm
        if (!use_ctrl) {
            uint32_t nq = (l == 0u) ? 0u : (lw.is_global ? 3u : 1u);
            InkARParams arp{M, blocks_in, M, nq, H, is_boundary ? blocks_in : 99u, 0u, 0u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, (l > 0u) ? lw.attn_query.gpu_addr : lw.mlp_query.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
            mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 9, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            // Fused cross_pass_msg + AttnRes + 3x ctrl_prep_mixed in 1 dispatch & 1 barrier!
            uint32_t nq = lw.is_global ? 3u : 1u;
            InkARParams arp{M, blocks_in, M, nq, H, is_boundary ? blocks_in : 99u, 0u, 1u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_loop_attn_prep);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.attn_query.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.cross_pass_queries.gpu_addr + (uint64_t)(l - LOOP_START) * 4ull * H * 4ull);
            mm_argtable_set_addr(at, 4, loop_messages.gpu_addr);
            mm_argtable_set_addr(at, 5, msg_4_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, ar_out_f32[0].gpu_addr);
            mm_argtable_set_addr(at, 7, ar_out_f32[1].gpu_addr);
            mm_argtable_set_addr(at, 8, ar_out_f32[2].gpu_addr);
            mm_argtable_set_addr(at, 9, ctrl_mixed[0].gpu_addr);
            mm_argtable_set_addr(at, 10, ctrl_mixed[1].gpu_addr);
            mm_argtable_set_addr(at, 11, ctrl_mixed[2].gpu_addr);
            mm_argtable_set_addr(at, 12, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            if (M <= 16u) {
                InkLoopParams lp{M, 0u, M, lw.is_global ? 1u : 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_ctrl_down_qkv_b16);
                mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                mm_argtable_set_addr(at, 3, lw.ctrl[0].down_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.ctrl[1].down_w.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.ctrl[2].down_w.gpu_addr);
                mm_argtable_set_addr(at, 6, ctrl_state[0].gpu_addr);
                mm_argtable_set_addr(at, 7, ctrl_state[1].gpu_addr);
                mm_argtable_set_addr(at, 8, ctrl_state[2].gpu_addr);
                mm_argtable_set_addr(at, 9, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 3, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                if (M >= ctrl_nax_min_m) {
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        uint64_t src_addr = lw.is_global ? ar_out_f32[ci].gpu_addr : ar_out_f32[0].gpu_addr;
                        InkLoopParams lpc{M, ci, M, 0u};
                        uint64_t plc = mm_push_constants(ctx, &lpc, sizeof(lpc));
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax_m16);
                        mm_argtable_set_addr(at, 0, src_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[ci].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[ci].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[ci].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[ci].gpu_addr);
                        mm_argtable_set_addr(at, 6, plc);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 1, 1, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_rms_norm_qkv);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 9, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    mm_enc_set_pipeline(ctx, p_ctrl_mix_qkv_h);
                    mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ar_out_f32[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ar_out_f32[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, ctrl_state[0].gpu_addr);
                    mm_argtable_set_addr(at, 5, ctrl_state[1].gpu_addr);
                    mm_argtable_set_addr(at, 6, ctrl_state[2].gpu_addr);
                    mm_argtable_set_addr(at, 7, lw.ctrl[0].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 8, lw.ctrl[0].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 9, lw.ctrl[1].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 10, lw.ctrl[1].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 11, lw.ctrl[2].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 12, lw.ctrl[2].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 13, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 14, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 15, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 16, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 36, 3u * M, 1, 64, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_rms_norm_qkv);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 9, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else {
                if (M <= 512u || (use_ctrl_sk_r10 && M <= 2048u)) {
                    const uint32_t sk_c = (M <= 64u) ? 8u : ((M <= 512u) ? 4u : 2u);
                    const uint64_t slot_sk_bytes = (uint64_t)sk_c * M * GATE_RANK * 4ull;
                    const bool use_sk64 = (M >= 33u);
                    InkGemmParams skp{M, GATE_RANK, 2u * H, sk_c};
                    uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                    mm_enc_set_pipeline(ctx, use_sk64 ? p_gemm_bf16_nax_sk_m64 : p_gemm_bf16_nax_sk_m32);
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        mm_argtable_set_addr(at, 0, ctrl_mixed[ci].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.ctrl[ci].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 2, sk_partial.gpu_addr + ci * slot_sk_bytes);
                        mm_argtable_set_addr(at, 3, psk);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (GATE_RANK + 31u) >> 5, sk_c, use_sk64 ? ((M + 63u) >> 6) : ((M + 31u) >> 5), 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                    InkGemmParams rp{M, GATE_RANK, sk_c, 0u};
                    uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                    mm_enc_set_pipeline(ctx, p_sk_reduce);
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        mm_argtable_set_addr(at, 0, sk_partial.gpu_addr + ci * slot_sk_bytes);
                        mm_argtable_set_addr(at, 1, ctrl_state[ci].gpu_addr);
                        mm_argtable_set_addr(at, 2, pr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (M * GATE_RANK + 255u) >> 8, 1, 1, 256, 1, 1);
                    }
                } else {
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        encode_bf16_linear(ctrl_mixed[ci].gpu_addr, lw.ctrl[ci].down_w.gpu_addr,
                                           ctrl_state[ci].gpu_addr, M, GATE_RANK, 2u * H, false);
                    }
                }
                mm_enc_barrier(ctx);
                if (M >= 64u) {
                    for (uint32_t ci = 0; ci < 3u; ++ci) {
                        uint64_t src_addr = lw.is_global ? ar_out_f32[ci].gpu_addr : ar_out_f32[0].gpu_addr;
                        InkLoopParams lp{M, ci, M, 0u};
                        uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax);
                        mm_argtable_set_addr(at, 0, src_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[ci].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[ci].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[ci].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[ci].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                    InkLoopParams lp_n{M, 0u, M, 0u};
                    uint64_t pln = mm_push_constants(ctx, &lp_n, sizeof(lp_n));
                    mm_enc_set_pipeline(ctx, p_rms_norm_qkv);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 9, pln);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    InkLoopParams lp{M, 0u, M, lw.is_global ? 1u : 0u};
                    uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                    mm_enc_set_pipeline(ctx, p_ctrl_apply_norm_qkv);
                    mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, ar_out_f32[1].gpu_addr);
                    mm_argtable_set_addr(at, 2, ar_out_f32[2].gpu_addr);
                    mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, ctrl_state[0].gpu_addr);
                    mm_argtable_set_addr(at, 5, ctrl_state[1].gpu_addr);
                    mm_argtable_set_addr(at, 6, ctrl_state[2].gpu_addr);
                    mm_argtable_set_addr(at, 7, lw.ctrl[0].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 8, lw.ctrl[0].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 9, lw.ctrl[1].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 10, lw.ctrl[1].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 11, lw.ctrl[2].forget_wt.gpu_addr);
                    mm_argtable_set_addr(at, 12, lw.ctrl[2].gain_wt.gpu_addr);
                    mm_argtable_set_addr(at, 13, lw.is_global ? lw.q_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 14, lw.is_global ? lw.k_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 15, lw.is_global ? lw.v_input_norm.gpu_addr : lw.attn_norm.gpu_addr);
                    mm_argtable_set_addr(at, 16, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 17, norm_k.gpu_addr);
                    mm_argtable_set_addr(at, 18, norm_v.gpu_addr);
                    mm_argtable_set_addr(at, 19, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 3, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }
        }

        // 2 & 3. QKV/R/Gate/Sink projections + Fused K/V short/dynamic conv + QKV prep!
        const uint32_t conv_ty = par_conv ? ((rows_per_slot + 63u) >> 6) : n_slots_in;
        uint32_t in_stride, r_off, gate_off, sink_off;
        size_t conv_st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * 1024u * 4ull);
        uint32_t kv_ring = layer_kv_ring(lw.is_global);
        uint64_t slot_kv_stride = layer_slot_kv_stride(lw.is_global);
        if (fuse_qkv) {
            uint64_t k_raw_addr, v_raw_addr;
            uint32_t k_stride, k_col_off, v_stride, v_col_off;
            if (!lw.is_global && !lw.is_looped) {
                in_stride = 8600u; r_off = 5120u; gate_off = 5504u; sink_off = 8576u;
                encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 8600u, H);
                k_raw_addr = in_proj_out.gpu_addr; v_raw_addr = in_proj_out.gpu_addr;
                k_stride = 8600u; k_col_off = 3072u; v_stride = 8600u; v_col_off = 4096u;
            } else if (!lw.is_global && lw.is_looped) {
                in_stride = 6552u; r_off = 3072u; gate_off = 3456u; sink_off = 6528u;
                uint64_t ka = use_ctrl ? norm_k.gpu_addr : norm_q.gpu_addr;
                uint64_t va = use_ctrl ? norm_v.gpu_addr : norm_q.gpu_addr;
                encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 6552u, H, false);
                encode_bf16_linear(ka, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1024u, H, false);
                encode_bf16_linear(va, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1024u, H, false);
                k_raw_addr = k_proj_out.gpu_addr; v_raw_addr = v_proj_out.gpu_addr;
                k_stride = 1024u; k_col_off = 0u; v_stride = 1024u; v_col_off = 0u;
            } else {
                in_stride = 6552u; r_off = 3072u; gate_off = 3456u; sink_off = 6528u;
                encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 6552u, H, false);
                encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1056u, H, false);
                encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1056u, H, false);
                k_raw_addr = k_proj_out.gpu_addr; v_raw_addr = v_proj_out.gpu_addr;
                k_stride = 1056u; k_col_off = 0u; v_stride = 1056u; v_col_off = 0u;
            }
            mm_enc_barrier(ctx);

            uint32_t fflags = (lw.is_global ? 1u : 0u) | (use_flash_pf ? 2u : 0u)
                            | (tree_mode ? 4u : 0u) | (save_xp ? 16u : 0u) | (var_mode ? 32u : 0u);
            InkFusedQkvPrepParams fp{M, in_stride, r_off, k_stride, k_col_off, v_stride, v_col_off,
                                     kv_ring, fflags, 8192u, 0.1f,
                                     tree_mode ? tree_lay->base_pos : 0u, n_slots_in, rows_per_slot, slot_kv_stride,
                                     {}, {}, {}, {}};
            for (uint32_t i = 0; i < MAX_SLOTS; ++i) fp.slot_id[i] = i;
            if (var_mode) {
                for (uint32_t i = 0; i < n_slots_in; ++i) {
                    fp.slot_off[i] = var_lay->off[i];
                    fp.slot_cnt[i] = var_lay->cnt[i];
                    fp.slot_id[i]  = var_lay->id[i];
                }
            } else if (tree_mode) {
                for (uint32_t i = 0; i < 16u; ++i) fp.tree_taps[i] = tree_lay->conv_taps[i];
            }
            uint64_t pfp = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_kv_sconv_qkv_prep);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, k_raw_addr);
            mm_argtable_set_addr(at, 2, v_raw_addr);
            mm_argtable_set_addr(at, 3, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 5, k_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 6, v_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 7, xp_k[v].gpu_addr);
            mm_argtable_set_addr(at, 8, xp_v[v].gpu_addr);
            mm_argtable_set_addr(at, 9, lw.q_scale.gpu_addr);
            mm_argtable_set_addr(at, 10, lw.r_scale.gpu_addr);
            mm_argtable_set_addr(at, 11, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 12, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 13, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 14, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 15, k_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 16, v_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 17, pfp);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 40, n_slots_in, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
            if (do_ckpt_seq) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
            }
        } else {
        if (!lw.is_global && !lw.is_looped) {
            in_stride = 8600u; r_off = 5120u; gate_off = 5504u; sink_off = 8576u;
            encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 8600u, H);
            mm_enc_barrier(ctx);

            InkConvParams cp_k = make_cp(1024u, in_stride, 3072u, (save_xp ? 16u : 0u));
            uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, k_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 4, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_k[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);

            InkConvParams cp_v = make_cp(1024u, in_stride, 4096u, 2u | (save_xp ? 16u : 0u));
            uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
            mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 4, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_v[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pv);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset, k_conv_st[v].buf, k_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset, v_conv_st[v].buf, v_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
                if (do_ckpt) {
                    mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + 3ull * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                    mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + 3ull * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
                }
            } else if (do_ckpt_seq) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
            }
        } else if (!lw.is_global && lw.is_looped) {
            in_stride = 6552u; r_off = 3072u; gate_off = 3456u; sink_off = 6528u;
            uint64_t ka = use_ctrl ? norm_k.gpu_addr : norm_q.gpu_addr;
            uint64_t va = use_ctrl ? norm_v.gpu_addr : norm_q.gpu_addr;
            encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 6552u, H, false);
            encode_bf16_linear(ka, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1024u, H, false);
            encode_bf16_linear(va, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1024u, H, false);
            mm_enc_barrier(ctx);

            InkConvParams cp_k = make_cp(1024u, 1024u, 0u, (save_xp ? 16u : 0u));
            uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, k_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, k_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, k_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 4, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_k[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);

            InkConvParams cp_v = make_cp(1024u, 1024u, 0u, 2u | (save_xp ? 16u : 0u));
            uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
            mm_argtable_set_addr(at, 0, v_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, v_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 4, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_v[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pv);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset, k_conv_st[v].buf, k_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset, v_conv_st[v].buf, v_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
                if (do_ckpt) {
                    mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + 3ull * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                    mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + 3ull * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
                }
            } else if (do_ckpt_seq) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
            }
        } else {
            in_stride = 6552u; r_off = 3072u; gate_off = 3456u; sink_off = 6528u;
            encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 6552u, H, false);
            encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, 1056u, H, false);
            encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, 1056u, H, false);
            mm_enc_barrier(ctx);

            InkConvParams cp_k = make_cp(1024u, 1056u, 0u, (save_xp ? 16u : 0u));
            uint64_t pk = mm_push_constants(ctx, &cp_k, sizeof(cp_k));
            mm_enc_set_pipeline(ctx, par_conv ? p_dynamic_conv_prefill : p_dynamic_conv);
            mm_argtable_set_addr(at, 0, k_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.k_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, k_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 4, xp_k[v].gpu_addr);
            mm_argtable_set_addr(at, 5, pk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);

            InkConvParams cp_v = make_cp(1024u, 1056u, 0u, 2u | (save_xp ? 16u : 0u));
            uint64_t pv = mm_push_constants(ctx, &cp_v, sizeof(cp_v));
            mm_argtable_set_addr(at, 0, v_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.v_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_st[v].gpu_addr + conv_st_off);
            mm_argtable_set_addr(at, 3, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 4, xp_v[v].gpu_addr);
            mm_argtable_set_addr(at, 5, pv);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1024u / 64u, conv_ty, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset, k_conv_st[v].buf, k_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset, v_conv_st[v].buf, v_conv_st[v].offset + conv_st_off, 3ull * 1024ull * 4ull);
                if (do_ckpt) {
                    mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + 3ull * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                    mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + 3ull * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
                }
            } else if (do_ckpt_seq) {
                mm_enc_copy_buf(ctx, xp_k[v].buf, xp_k[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_k[v].buf, ckpt_k[v].offset, 3ull * 1024ull * 4ull);
                mm_enc_copy_buf(ctx, xp_v[v].buf, xp_v[v].offset + (size_t)ckpt_local * 1024ull * 4ull, ckpt_v[v].buf, ckpt_v[v].offset, 3ull * 1024ull * 4ull);
            }
        }

        // 3. Q/K/V/R L2-clip + Unit-RMS V + Global log_tau + Write per-visit KV cache [v]
        {
            uint32_t prep_flags = (lw.is_global ? 1u : 0u) | (use_flash_pf ? 2u : 0u) | (tree_mode ? 4u : 0u);
            InkPrepParams pp{M, in_stride, r_off, kv_ring, prep_flags, 8192u, 0.1f, tree_mode ? tree_lay->base_pos : 0u, slot_kv_stride};
            uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
            mm_enc_set_pipeline(ctx, p_qkv_prep);
            mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 1, k_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 2, v_conv_out.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.q_scale.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.r_scale.gpu_addr);
            mm_argtable_set_addr(at, 5, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 9, k_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 10, v_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 40, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }
        }

        // 4. Banded-Sink Attention + fused sigmoid(gate_attn)
        if (is_prefill && var_mode) {
            for (uint32_t r = 0u; r < n_slots_in; ++r) {
                uint32_t r_off_row = var_lay->off[r];
                uint32_t r_cnt     = var_lay->cnt[r];
                uint32_t r_sid     = var_lay->id[r];
                uint32_t r_spos    = var_lay->start_pos[r];
                InkFlashParams fp{r_cnt, r_spos, in_stride, gate_off, sink_off, kv_ring,
                                  lw.is_global ? 0u : SWA_WIN, 0u, (uint64_t)r_sid * slot_kv_stride};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr + (uint64_t)r_off_row * 3072ull * 2ull);
                mm_argtable_set_addr(at, 1, r_buf.gpu_addr + (uint64_t)r_off_row * 384ull * 2ull);
                mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
                mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr);
                mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr + (uint64_t)r_off_row * in_stride * 2ull);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr + (uint64_t)r_off_row * 3072ull * 2ull);
                mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (r_cnt + 31u) / 32u, HQ, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx);
        } else if (use_flash_pf) {
            InkFlashParams fp{M, prefill_start_pos, in_stride, gate_off, sink_off, kv_ring,
                              lw.is_global ? 0u : SWA_WIN, 0u, (uint64_t)base_slot * slot_kv_stride};
            uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
            const bool bk128 = use_pf_bk128 && (prefill_start_pos + M >= 256u);
            mm_enc_set_pipeline(ctx, bk128 ? p_attn_prefill_flash_nax_bk128 : p_attn_prefill_flash_nax);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 6, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (M + 31u) / 32u, HQ, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else if (use_slot_attn && var_mode && !is_prefill && n_slots_in >= 16u && max_pos_in_batch >= 96u && max_pos_in_batch < 4096u) {
            // Move 37 R10: Slot-Grouped Shared-KV GQA-3 Verify Attention (4x-6x less KV DRAM across c2..c64!)
            InkSlotAttnParams sap{n_slots_in, in_stride, gate_off, sink_off, kv_ring, lw.is_global ? 0u : SWA_WIN, slot_kv_stride, {}, {}, {}, {}};
            for (uint32_t r = 0u; r < n_slots_in; ++r) {
                sap.slot_off[r] = var_lay->off[r];
                sap.slot_cnt[r] = var_lay->cnt[r];
                sap.slot_id[r]  = var_lay->id[r];
                sap.slot_p0[r]  = var_lay->start_pos[r];
            }
            uint64_t pa = mm_push_constants(ctx, &sap, sizeof(sap));
            mm_enc_set_pipeline(ctx, p_attn_verify_slot_gqa3);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 6, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_slots_in * 8u, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            uint32_t eff_ctx = lw.is_global ? (max_pos_in_batch + 1u) : std::min<uint32_t>(max_pos_in_batch + 1u, SWA_WIN);
            uint32_t n_splits = 1u;
            if (eff_ctx >= 1024u && M <= 32u) {
                uint32_t max_tgs = (eff_ctx >= 32768u) ? 1024u : 512u;
                n_splits = std::min<uint32_t>(MAX_SPLITS, std::max<uint32_t>(2u, eff_ctx / 512u));
                if (M * 8u * n_splits > max_tgs) n_splits = std::max<uint32_t>(1u, max_tgs / (M * 8u));
            }
            InkAttnParams ap{M, in_stride, gate_off, sink_off, kv_ring, lw.is_global ? 0u : SWA_WIN, n_splits,
                             tree_mode ? tree_lay->base_pos : 0u, tree_mode ? 1u : 0u, 0u, slot_kv_stride, {}, {}};
            if (tree_mode) {
                for (uint32_t i = 0; i < 16u; ++i) {
                    ap.tree_anc_lo[i] = tree_lay->anc_lo[i];
                    ap.tree_anc_hi[i] = tree_lay->anc_hi[i];
                }
            }
            uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
            mm_enc_set_pipeline(ctx, p_attn_decode_gqa3);
            mm_argtable_set_addr(at, 0, q_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr);
            mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr);
            mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
            mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr);
            mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
            mm_argtable_set_addr(at, 8, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 9, part_o.gpu_addr);
            mm_argtable_set_addr(at, 10, part_ml.gpu_addr);
            mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M * 8u, n_splits, 1, 96, 1, 1);
            mm_enc_barrier(ctx);

            if (n_splits > 1u) {
                mm_enc_set_pipeline(ctx, p_attn_merge_gate);
                mm_argtable_set_addr(at, 0, part_o.gpu_addr);
                mm_argtable_set_addr(at, 1, part_ml.gpu_addr);
                mm_argtable_set_addr(at, 2, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 3, attn_out.gpu_addr);
                mm_argtable_set_addr(at, 4, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M * HQ, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 5 & 6. O_proj [2304, 3072] + attn_sconv + MLP AttnRes + RMSNorm / loop_mlp_prep
        {
            uint32_t mlp_blocks = blocks_in + (is_boundary ? 1u : 0u);
            if (M <= 8u && !par_conv) {
                uint32_t flags = (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
                size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
                InkConvParams cp = make_cp(H, 3072u, 0u, flags);
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, (M == 1u) ? p_gemv_o_sconv_b1 : p_gemv_o_sconv_mb);
                mm_argtable_set_addr(at, 0, attn_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.o_proj.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.attn_sconv.gpu_addr);
                mm_argtable_set_addr(at, 3, attn_conv_st[v].gpu_addr + st_off);
                mm_argtable_set_addr(at, 4, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, res_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, xp_attn[v].gpu_addr);
                mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 3u) >> 2, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
                if (do_ckpt_seq) {
                    mm_enc_copy_buf(ctx, xp_attn[v].buf, xp_attn[v].offset + (size_t)ckpt_local * H * 4ull, ckpt_attn[v].buf, ckpt_attn[v].offset, 3ull * H * 4ull);
                }
            } else if (M >= 9u && M <= 128u && !par_conv) {
            constexpr uint32_t SK = 2u;
            InkGemmParams skp{M, H, 3072u, SK};
            uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
            const bool use_m64 = (M >= 33u);
            const bool use_m32 = (M >= 17u && M <= 32u);
            mm_enc_set_pipeline(ctx, use_m64 ? p_gemm_bf16_nax_sk_m64 : (use_m32 ? p_gemm_bf16_nax_sk_m32 : p_gemm_bf16_nax_sk));
            mm_argtable_set_addr(at, 0, attn_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.o_proj.gpu_addr);
            mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 3, psk);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, use_m64 ? ((M + 63u) >> 6) : (use_m32 ? ((M + 31u) >> 5) : ((M + 15u) >> 4)), 128, 1, 1);
            mm_enc_barrier(ctx);

            uint32_t flags = (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, SK, 0u, flags);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_sk_attn_sconv);
            mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, attn_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_attn[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots_in, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (do_ckpt_seq) {
                mm_enc_copy_buf(ctx, xp_attn[v].buf, xp_attn[v].offset + (size_t)ckpt_local * H * 4ull, ckpt_attn[v].buf, ckpt_attn[v].offset, 3ull * H * 4ull);
            }
        } else {
            encode_bf16_linear(attn_out.gpu_addr, lw.o_proj.gpu_addr, o_out.gpu_addr, M, H, 3072u);
            mm_enc_barrier(ctx);
            uint32_t flags = 2u | (is_boundary ? 0u : 8u) | (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, H, 0u, flags);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, o_out.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.attn_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, attn_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_attn[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, conv_ty, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_attn[v].buf, xp_attn[v].offset, attn_conv_st[v].buf, attn_conv_st[v].offset + st_off, 3ull * H * 4ull);
                if (do_ckpt) {
                    mm_enc_copy_buf(ctx, xp_attn[v].buf, xp_attn[v].offset + 3ull * H * 4ull, ckpt_attn[v].buf, ckpt_attn[v].offset, 3ull * H * 4ull);
                }
            }
        }

        // 6. MLP AttnRes (+ optional MLP Controller on Passes 2 & 3) + RMSNorm
        {
            if (!use_ctrl) {
                InkARParams arp{M, mlp_blocks, M, 1u, H, 99u, 1u /*partial_is_f32*/, 0u};
                uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.mlp_query.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.mlp_norm.gpu_addr);
                mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
                mm_argtable_set_addr(at, 9, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                // Fused MLP AttnRes + ctrl_prep_mixed(3) in 1 dispatch & 1 barrier!
                InkARParams arp{M, mlp_blocks, M, 1u, H, 99u, 1u, 1u};
                uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                mm_enc_set_pipeline(ctx, p_loop_mlp_prep);
                mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.mlp_query.gpu_addr);
                mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, ar_out_f32[0].gpu_addr);
                mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                InkLoopParams lp{M, 3u, M, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (M <= 16u) {
                    mm_enc_set_pipeline(ctx, p_ctrl_down_b16);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.ctrl[3].down_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                    mm_argtable_set_addr(at, 3, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    if (M >= ctrl_nax_min_m) {
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax_m16);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 1, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);
                    } else {
                        mm_enc_set_pipeline(ctx, p_ctrl_mix_h);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 36, M, 1, 64, 1, 1);
                        mm_enc_barrier(ctx);
                    }

                    InkNormParams np{M, H, 1u, 2u};
                    uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                    mm_enc_set_pipeline(ctx, p_rms_norm);
                    mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.mlp_norm.gpu_addr);
                    mm_argtable_set_addr(at, 2, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 3, pn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    if (M <= 512u || (use_ctrl_sk_r10 && M <= 2048u)) {
                        const uint32_t sk_c = (M <= 64u) ? 8u : ((M <= 512u) ? 4u : 2u);
                        const bool use_sk64 = (M >= 33u);
                        InkGemmParams skp{M, GATE_RANK, 2u * H, sk_c};
                        uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                        mm_enc_set_pipeline(ctx, use_sk64 ? p_gemm_bf16_nax_sk_m64 : p_gemm_bf16_nax_sk_m32);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.ctrl[3].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                        mm_argtable_set_addr(at, 3, psk);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (GATE_RANK + 31u) >> 5, sk_c, use_sk64 ? ((M + 63u) >> 6) : ((M + 31u) >> 5), 128, 1, 1);
                        mm_enc_barrier(ctx);
                        InkGemmParams rp{M, GATE_RANK, sk_c, 0u};
                        uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                        mm_enc_set_pipeline(ctx, p_sk_reduce);
                        mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                        mm_argtable_set_addr(at, 1, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 2, pr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (M * GATE_RANK + 255u) >> 8, 1, 1, 256, 1, 1);
                    } else {
                        encode_bf16_linear(ctrl_mixed[0].gpu_addr, lw.ctrl[3].down_w.gpu_addr,
                                           ctrl_state[0].gpu_addr, M, GATE_RANK, 2u * H, false);
                    }
                    mm_enc_barrier(ctx);

                    if (M >= 64u) {
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_nax);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 6, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);

                        InkNormParams np{M, H, 1u, 2u};
                        uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                        mm_enc_set_pipeline(ctx, p_rms_norm);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.mlp_norm.gpu_addr);
                        mm_argtable_set_addr(at, 2, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 3, pn);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    } else {
                        mm_enc_set_pipeline(ctx, p_ctrl_apply_norm);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr);
                        mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.ctrl[3].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[3].gain_wt.gpu_addr);
                        mm_argtable_set_addr(at, 5, lw.mlp_norm.gpu_addr);
                        mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 7, pl);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                }
            }
        }
        }

        // 7 & 8. Router (128 experts) + MoE Experts (NVFP4 L0..19, MXFP8 L20..23)
        InkMoeParams mp_gu{M, INTER, H, TOP_K};
        InkMoeParams mp_dn{M, H, INTER, TOP_K};
        uint64_t p_gu = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
        uint64_t p_dn = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));

        if (M == 1u) {
            InkGemmParams gp{1u, N_EXPERTS, H, 2u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
            mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
            mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1);
            mm_enc_barrier(ctx);

            InkRouteParams rp{1u, H, N_EXPERTS, TOP_K, 8.0f};
            uint64_t pa = mm_push_constants(ctx, &rp, sizeof(rp));
            mm_enc_set_pipeline(ctx, p_router_select);
            mm_argtable_set_addr(at, 0, router_logits.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
            mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
            mm_argtable_set_addr(at, 3, router_w.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 32, 1, 1);
            mm_enc_barrier(ctx);

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.phi2.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 4, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 5, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 4, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 5, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else if (M < moe_nax_min) {
            uint32_t sk_used = 1u;
            uint64_t rtr_src = router_logits.gpu_addr;
            if (M <= 3u) {
                InkGemmParams gp{M, N_EXPERTS, H, 2u};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
                mm_argtable_set_addr(at, 3, pg);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1);
            } else {
                sk_used = 8u;
                rtr_src = sk_partial.gpu_addr;
                InkGemmParams skp{M, N_EXPERTS, H, sk_used};
                uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 3, psk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, sk_used, (M + 15u) >> 4, 128, 1, 1);
            }
            mm_enc_barrier(ctx);

            InkFusedRouteBucketParams fp{M, sk_used, (INTER + 3u) >> 2, (H + 7u) >> 3, 8.0f};
            uint64_t pf = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_router_select_tiles4);
            mm_argtable_set_addr(at, 0, rtr_src);
            mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
            mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
            mm_argtable_set_addr(at, 3, router_w.gpu_addr);
            mm_argtable_set_addr(at, 4, nax_tiles_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
            mm_argtable_set_addr(at, 6, ind_gu.gpu_addr);
            mm_argtable_set_addr(at, 7, ind_down.gpu_addr);
            mm_argtable_set_addr(at, 8, pf);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            if (!lw.is_mxfp8) {
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp4);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 7, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp4);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 7, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp4);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p_gu);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp4);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p_dn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else {
            const bool use_split = (moe_split_grp_max > 0u) && (M <= 512u);
            const bool use_r10_pf = (!use_split && use_pf_moe_r10 && p_moe_gu_nv_r10_m64 != nullptr);
            const bool use_pf128 = (!use_r10_pf && M >= moe_nax128_min);
            const bool use_nax16 = (!use_split && !use_r10_pf && !use_pf128 && M <= moe_nax16_max);
            const uint32_t tm_nax = use_nax16 ? 16u : (use_pf128 ? 128u : 64u);
            if (use_split) {
                // Move 37 R8/R9/R10: Split-K BM=32/64 NAX router + 2-Bucket Direct-Gather (ZERO gather, -48 barriers!) or 3-Bucket Wave MoE up to M=512 (c64)!
                const bool use_r10_2bkt = (c64_moe_r10_mode == 2) && (p_moe_gu_nv_r10_m64 != nullptr) && (M >= 49u);
                const uint32_t sk_r = (M <= 32u) ? 12u : ((M <= 64u) ? 6u : ((M <= 256u) ? 4u : 2u));
                const bool use_sk64 = (M >= 33u);
                InkGemmParams skp{M, N_EXPERTS, H, sk_r};
                uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                mm_enc_set_pipeline(ctx, use_sk64 ? p_gemm_bf16_nax_sk_m64 : p_gemm_bf16_nax_sk_m32);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 3, psk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, sk_r, use_sk64 ? ((M + 63u) >> 6) : ((M + 31u) >> 5), 128, 1, 1);
                mm_enc_barrier(ctx);

                InkSplitRouteParams srp{
                    M, sk_r, moe_split_grp_max,
                    use_r10_2bkt ? moe_split_grp_max : moe_split_nax16_max,
                    (INTER + 3u) >> 2, (H + 7u) >> 3, (2u * INTER + 63u) >> 6, (H + 63u) >> 6,
                    (H + 511u) >> 9, 8.0f
                };
                uint64_t psrp = mm_push_constants(ctx, &srp, sizeof(srp));
                if (M >= 33u) {
                    // Move 37 R10: 80-Core Parallel Split-K Router + SIMD-Prefix-Sum Bucket Builder (-7.5ms @ c64!)
                    mm_enc_set_pipeline(ctx, p_router_select_sk_par);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, psrp);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_moe_split_tiles_par);
                    mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, ind_split.gpu_addr);
                    mm_argtable_set_addr(at, 4, psrp);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    mm_enc_set_pipeline(ctx, p_router_select_sk_split);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 6, ind_split.gpu_addr);
                    mm_argtable_set_addr(at, 7, psrp);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }

                if (!use_r10_2bkt) {
                    InkGemmParams gp_g{M * TOP_K, TOP_K, H, lw.is_mxfp8 ? 1u : 0u};
                    uint64_t pg_g = mm_push_constants(ctx, &gp_g, sizeof(gp_g));
                    mm_enc_set_pipeline(ctx, p_moe_gather);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 3, pg_g);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 72ull, 64, 1, 1);
                    mm_enc_barrier(ctx);
                }

                const uint64_t grp_mid_addr = moe_mid.gpu_addr + (12ull << 20);
                const uint64_t tiles_grp    = nax_tiles_buf.gpu_addr;
                const uint64_t tiles_nax16  = nax_tiles_buf.gpu_addr + 512ull * 12ull;
                const uint64_t tiles_nax64  = nax_tiles_buf.gpu_addr + 1024ull * 12ull;

                if (!lw.is_mxfp8) {
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp4);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, grp_mid_addr);
                    mm_argtable_set_addr(at, 7, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 0ull, 128, 1, 1);

                    if (use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_r10_m64);
                        mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax16);
                        mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                        mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                        mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 7, p_gu);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 24ull, 128, 1, 1);

                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax64_r10);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp4);
                    mm_argtable_set_addr(at, 0, grp_mid_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 12ull, 128, 1, 1);

                    if (use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_r10_m64);
                        mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax16);
                        mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 36ull, 128, 1, 1);

                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax64_r10);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp4);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, grp_mid_addr);
                    mm_argtable_set_addr(at, 6, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 0ull, 128, 1, 1);

                    if (use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_gu_mx_r10_m64);
                        mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax16);
                        mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                        mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                        mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 6, p_gu);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 24ull, 128, 1, 1);

                        mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax64_r10);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp4);
                    mm_argtable_set_addr(at, 0, grp_mid_addr);
                    mm_argtable_set_addr(at, 1, tiles_grp);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 12ull, 128, 1, 1);

                    if (use_r10_2bkt) {
                        mm_enc_set_pipeline(ctx, p_moe_dn_mx_r10_m64);
                        mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax16);
                        mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 36ull, 128, 1, 1);

                        mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax64_r10);
                        mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                }
            } else {
                if (M <= 256u) {
                    const uint32_t sk_r = (M <= 32u) ? 12u : ((M <= 64u) ? 6u : 4u);
                    InkGemmParams skp{M, N_EXPERTS, H, sk_r};
                    uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                    mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m32);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 3, psk);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, sk_r, (M + 31u) >> 5, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    InkFusedRouteBucketParams fp{M, sk_r | (tm_nax << 16u), (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 8.0f};
                    uint64_t pf = mm_push_constants(ctx, &fp, sizeof(fp));
                    mm_enc_set_pipeline(ctx, p_router_select_sk_nax);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 6, ind_gu.gpu_addr);
                    mm_argtable_set_addr(at, 7, ind_down.gpu_addr);
                    mm_argtable_set_addr(at, 8, pf);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    InkGemmParams gp{M, N_EXPERTS, H, 2u};
                    uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                    mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m128_out);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_logits.gpu_addr);
                    mm_argtable_set_addr(at, 3, pg);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N_EXPERTS + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    InkRouteParams rp{M, H, N_EXPERTS, TOP_K, 8.0f};
                    uint64_t pa = mm_push_constants(ctx, &rp, sizeof(rp));
                    mm_enc_set_pipeline(ctx, p_router_select);
                    mm_argtable_set_addr(at, 0, router_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, pa);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
                    mm_enc_barrier(ctx);

                    InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, tm_nax};
                    uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
                    mm_enc_set_pipeline(ctx, p_nax_tiles);
                    mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                    mm_argtable_set_addr(at, 4, ind_down.gpu_addr);
                    mm_argtable_set_addr(at, 5, pnb);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }

                if (!use_r10_pf) {
                    InkGemmParams gp_g{M * TOP_K, TOP_K, H, lw.is_mxfp8 ? 1u : 0u};
                    uint64_t pg_g = mm_push_constants(ctx, &gp_g, sizeof(gp_g));
                    mm_enc_set_pipeline(ctx, p_moe_gather);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr);
                    mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 3, pg_g);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (H + 511u) >> 9, M * TOP_K, 1, 64, 1, 1);
                    mm_enc_barrier(ctx);
                }

                const uint32_t tg_moe = use_pf128 ? 256u : 128u;
                if (!lw.is_mxfp8) {
                    mm_enc_set_pipeline(ctx, use_r10_pf ? p_moe_gu_nv_r10_m64 : (use_nax16 ? p_moe_gu_nv_nax16 : (use_pf128 ? p_moe_gu_nv_nax128 : p_moe_gu_nv_nax)));
                    mm_argtable_set_addr(at, 0, use_r10_pf ? norm_q.gpu_addr : moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, tg_moe, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, use_r10_pf ? p_moe_dn_nv_r10_m64 : (use_nax16 ? p_moe_dn_nv_nax16 : (use_pf128 ? p_moe_dn_nv_nax128 : p_moe_dn_nv_nax)));
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 7, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, tg_moe, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    mm_enc_set_pipeline(ctx, use_r10_pf ? p_moe_gu_mx_r10_m64 : (use_nax16 ? p_moe_gu_mx_nax16 : (use_pf128 ? p_moe_gu_mx_nax128 : p_moe_gu_mx_nax)));
                    mm_argtable_set_addr(at, 0, use_r10_pf ? norm_q.gpu_addr : moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_gu);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, tg_moe, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_enc_set_pipeline(ctx, use_r10_pf ? p_moe_dn_mx_r10_m64 : (use_nax16 ? p_moe_dn_mx_nax16 : (use_pf128 ? p_moe_dn_mx_nax128 : p_moe_dn_mx_nax)));
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p_dn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, tg_moe, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }
        }

        // 9. Top-8 combine + mlp_sconv + F32 residual add -> BF16 h_buf (per-visit state [v]!)
        if (M >= 64u && par_conv) {
            size_t st_off = (size_t)base_slot * 3u * H * 4ull;
            InkConvParams cp = make_cp(H, H, 0u, 0u);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_moe_combine_sconv_pf);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, mlp_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_mlp[v].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, conv_ty, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset, mlp_conv_st[v].buf, mlp_conv_st[v].offset + st_off, 3ull * H * 4ull);
            if (do_ckpt) {
                mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset + 3ull * H * 4ull, ckpt_mlp[v].buf, ckpt_mlp[v].offset, 3ull * H * 4ull);
            }
        } else if (M >= 64u && !var_mode) {
            mm_enc_set_pipeline(ctx, p_moe_combine);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, moe_out_f32.gpu_addr);
            mm_argtable_set_addr(at, 3, p_dn);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 255u) / 256u, M, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            uint32_t flags = 1u | 4u | 8u | (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, H, 0u, flags);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, par_conv ? p_short_conv_prefill : p_short_conv);
            mm_argtable_set_addr(at, 0, moe_out_f32.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 2, mlp_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 3, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, xp_mlp[v].gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, conv_ty, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (par_conv) {
                mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset, mlp_conv_st[v].buf, mlp_conv_st[v].offset + st_off, 3ull * H * 4ull);
            }
        } else {
            uint32_t flags = (save_xp ? 16u : 0u);
            size_t st_off = var_mode ? 0ull : ((size_t)base_slot * 3u * H * 4ull);
            InkConvParams cp = make_cp(H, H, 0u, flags);
            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
            mm_enc_set_pipeline(ctx, p_moe_combine_sconv);
            mm_argtable_set_addr(at, 0, moe_down.gpu_addr);
            mm_argtable_set_addr(at, 1, router_w.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.mlp_sconv.gpu_addr);
            mm_argtable_set_addr(at, 3, mlp_conv_st[v].gpu_addr + st_off);
            mm_argtable_set_addr(at, 4, res_buf.gpu_addr);
            mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 6, xp_mlp[v].gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, n_slots_in, 1, 64, 1, 1);
            mm_enc_barrier(ctx);
            if (do_ckpt_seq) {
                mm_enc_copy_buf(ctx, xp_mlp[v].buf, xp_mlp[v].offset + (size_t)ckpt_local * H * 4ull, ckpt_mlp[v].buf, ckpt_mlp[v].offset, 3ull * H * 4ull);
            }
        }
    }

public:
    static constexpr size_t TOPK_PV_OFF = 0ull;
    static constexpr size_t TOPK_PI_OFF = 512ull * TOPK_CHUNKS * TOPK_MAX_K * 4ull;
    static constexpr size_t TOPK_OV_OFF = TOPK_PI_OFF * 2ull;
    static constexpr size_t TOPK_OI_OFF = TOPK_OV_OFF + 512ull * TOPK_MAX_K * 4ull;

    double forward_batch(const uint32_t* tok_ids, const uint32_t* positions, const uint32_t* slots,
                         uint32_t M, uint32_t n_slots_in, uint32_t rows_per_slot, uint32_t base_slot,
                         bool is_prefill, uint32_t prefill_start_pos, bool save_xp,
                         bool capture_dspark, uint32_t logits_mode, LayerDiag* out_diag = nullptr,
                         const VarSlotLayout* var_lay = nullptr, const TreeVerifyLayout* tree_lay = nullptr,
                         uint32_t gpu_topk = 0u, bool inline_flush_obs = false, uint32_t ckpt_local = 0u,
                         const uint32_t* mm_local_pos = nullptr, const uint16_t* mm_chunk_embeds = nullptr,
                         uint32_t mm_n = 0u) {
        if (mm_n == 0u) {
            std::memcpy(tok_ids_buf.cpu_ptr, tok_ids, M * sizeof(uint32_t));
        } else {
            uint32_t* dst_ids = (uint32_t*)tok_ids_buf.cpu_ptr;
            for (uint32_t i = 0u; i < M; ++i) dst_ids[i] = (tok_ids[i] < VOCAB_PAD) ? tok_ids[i] : 0u;
            uint32_t n_copy = std::min(mm_n, M);
            std::memcpy(router_ids.cpu_ptr, mm_local_pos, n_copy * sizeof(uint32_t));
            std::memcpy(o_out.cpu_ptr, mm_chunk_embeds, (size_t)n_copy * H * sizeof(uint16_t));
            mm_n = n_copy;
        }
        std::memcpy(row_pos_buf.cpu_ptr, positions, M * sizeof(uint32_t));
        std::memcpy(row_slot_buf.cpu_ptr, slots, M * sizeof(uint32_t));
        uint32_t max_pos = 0;
        for (uint32_t i = 0; i < M; ++i) max_pos = std::max(max_pos, positions[i]);

        auto t0 = std::chrono::steady_clock::now();

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        if (inline_flush_obs) {
            for (uint32_t ps = 0; ps < MAX_SLOTS; ++ps) {
                if (!pending_obs_list[ps].valid) continue;
                PendingObs po = pending_obs_list[ps];
                pending_obs_list[ps].valid = false;
                if (weights.dflash2.loaded) encode_dflash2_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
                else                        encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
                mm_enc_barrier(ctx);
            }
        }
        {
            InkEmbedParams ep{M, H};
            uint64_t pa = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_embed_norm);
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            encode_pending_conv_rollbacks();
            mm_enc_barrier(ctx);
            if (mm_n > 0u) {
                // Scatter multimodal soft embeddings directly into post-embed_norm h_buf
                // (reuses idle router_ids & o_out staging slices -> +0.00 MiB extra RSS!).
                InkEmbedParams sp{mm_n, H};
                uint64_t psa = mm_push_constants(ctx, &sp, sizeof(sp));
                mm_enc_set_pipeline(ctx, p_scatter_embeds);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 1, o_out.gpu_addr);
                mm_argtable_set_addr(at, 2, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 3, psa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, mm_n, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }
        for (uint32_t v = 0; v < N_VISITS; ++v) {
            encode_visit(v, M, n_slots_in, rows_per_slot, base_slot, is_prefill, prefill_start_pos,
                         save_xp, capture_dspark, out_diag != nullptr, max_pos, var_lay, tree_lay, ckpt_local);
        }

        // Final AttnRes (4 completed blocks [0..3] + h_buf) + fused final_norm -> norm_q [M, H] BF16
        {
            InkARParams arp{M, 4u, M, 1u, H, 99u, 0u, 0u};
            uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, h_buf.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.output_query.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 5, weights.final_norm.gpu_addr);
            mm_argtable_set_addr(at, 6, norm_q.gpu_addr);
            mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
            mm_argtable_set_addr(at, 8, norm_v.gpu_addr);
            mm_argtable_set_addr(at, 9, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
            if (capture_dspark) {
                mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset,
                                capture_taps.buf, capture_taps.offset + 3ull * M * H * 2ull,
                                (size_t)M * H * 2ull);
            }
        }
        if (out_diag) {
            mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset + (size_t)(M - 1u) * H * 2ull,
                            diag_buf.buf, diag_buf.offset + 7ull * H * 2ull,
                            (size_t)H * 2ull);
        }

        last_gpu_topk_k = 0u;
        last_gpu_topk_rows = 0u;
        if (logits_mode > 0u) {
            uint32_t lm_rows = (logits_mode == 1u) ? 1u : ((logits_mode == 3u && var_lay) ? n_slots_in : M);
            uint64_t x_addr = norm_q.gpu_addr + ((logits_mode == 1u) ? (uint64_t)(M - 1u) * H * 2ull : 0ull);
            if (logits_mode == 3u && var_lay) {
                for (uint32_t r = 0u; r < n_slots_in; ++r) {
                    uint32_t last_row = var_lay->off[r] + var_lay->cnt[r] - 1u;
                    mm_enc_copy_buf(ctx, norm_q.buf, norm_q.offset + (size_t)last_row * H * 2ull,
                                    o_out.buf, o_out.offset + (size_t)r * H * 2ull,
                                    (size_t)H * 2ull);
                }
                mm_enc_barrier(ctx);
                x_addr = o_out.gpu_addr;
            }
            InkGemmParams gp{lm_rows, VOCAB, H, 1u /*softcap30*/};
            uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, logits_buf.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_argtable(ctx, at);
            if (lm_rows > 32u) {
                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m128_out);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 127u) >> 7, 1, 128, 1, 1);
            } else if (lm_rows > 16u) {
                mm_enc_set_pipeline(ctx, p_unembed_nax_m32);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 31u) >> 5, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_unembed_nax);
                mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (lm_rows + 15u) >> 4, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx);

            if (gpu_topk > 0u && gpu_topk <= TOPK_MAX_K && gpu_topk_mode != GPU_TOPK_OFF && lm_rows <= 512u) {
                // Zero-RSS Exact GPU Batched Top-K (aliases idle moe_mid!)
                InkTopkParams tkp{lm_rows, VOCAB, gpu_topk, TOPK_CHUNKS};
                uint64_t ptk = mm_push_constants(ctx, &tkp, sizeof(tkp));
                mm_enc_set_pipeline(ctx, p_topk_stage1);
                mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_mid.gpu_addr + TOPK_PV_OFF);
                mm_argtable_set_addr(at, 2, moe_mid.gpu_addr + TOPK_PI_OFF);
                mm_argtable_set_addr(at, 3, ptk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, TOPK_CHUNKS, lm_rows, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_topk_stage2);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr + TOPK_PV_OFF);
                mm_argtable_set_addr(at, 1, moe_mid.gpu_addr + TOPK_PI_OFF);
                mm_argtable_set_addr(at, 2, moe_mid.gpu_addr + TOPK_OV_OFF);
                mm_argtable_set_addr(at, 3, moe_mid.gpu_addr + TOPK_OI_OFF);
                mm_argtable_set_addr(at, 4, argmax_buf.gpu_addr);
                mm_argtable_set_addr(at, 5, ptk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, lm_rows, 1, 1, 256, 1, 1);
                last_gpu_topk_k = gpu_topk;
                last_gpu_topk_rows = lm_rows;
            } else {
                InkArgmaxParams ap{lm_rows, VOCAB};
                uint64_t paa = mm_push_constants(ctx, &ap, sizeof(ap));
                mm_enc_set_pipeline(ctx, p_argmax_f32);
                mm_argtable_set_addr(at, 0, logits_buf.gpu_addr);
                mm_argtable_set_addr(at, 1, argmax_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, paa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, lm_rows, 1, 1, 256, 1, 1);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        auto t2 = std::chrono::steady_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
        stats.bank0_ms += ms * 0.5;
        stats.bank1_ms += ms * 0.5;
        stats.total_ms += ms;
        stats.calls++;

        if (out_diag) {
            const uint16_t* db = (const uint16_t*)diag_buf.cpu_ptr;
            for (uint32_t i = 0; i < 8u; ++i) {
                double ss = 0.0;
                for (uint32_t d = 0; d < H; ++d) {
                    double v = bf16_to_f32(db[(size_t)i * H + d]);
                    ss += v * v;
                }
                out_diag->l2[i] = std::sqrt(ss);
            }
        }
        return ms;
    }

    void encode_dflash2_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        if (count == 0u) return;
        if (base_pos > dsp_committed[slot]) df2_from[slot] = base_pos;
        auto enc_nv = [&](uint64_t x_addr, uint64_t w_addr, uint64_t s_addr, uint64_t y_addr,
                          uint32_t M, uint32_t N, uint32_t K, uint32_t sp1, uint32_t sp2,
                          float s20, float s21, float s22) {
            InkNvfp4Params np{M, N, K, sp1, sp2, 0u, s20, s21, s22, 0u};
            uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
            const bool use_m64 = (M >= 33u);
            mm_enc_set_pipeline(ctx, use_m64 ? p_gemm_nvfp4_bf16_nax_m64 : p_gemm_nvfp4_bf16_nax);
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, w_addr);
            mm_argtable_set_addr(at, 2, s_addr);
            mm_argtable_set_addr(at, 3, y_addr);
            mm_argtable_set_addr(at, 4, pn);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, use_m64 ? ((M + 63u) >> 6) : ((M + 15u) >> 4), 1, 128, 1, 1);
        };
        for (uint32_t off = 0u; off < count; off += DF2_OBS_CHUNK) {
            uint32_t cnt = std::min(DF2_OBS_CHUNK, count - off);
            {
                InkDf2PackParams pp{cnt, stride_m, row_off + off, 0u};
                uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
                mm_enc_set_pipeline(ctx, p_df2_pack_taps);
                mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_taps_packed.gpu_addr);
                mm_argtable_set_addr(at, 2, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, cnt, 4, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (cnt <= 32u) {
                constexpr uint32_t SK = 4u;
                InkNvfp4Params np{cnt, H, 4u * H, 0xFFFFFFFFu, 0xFFFFFFFFu, SK, weights.dflash2.fc.s2[0], 1.0f, 1.0f, 0u};
                uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                mm_enc_set_pipeline(ctx, p_gemm_nvfp4_nax_sk);
                mm_argtable_set_addr(at, 0, df2_taps_packed.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dflash2.fc.w.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dflash2.fc.s.gpu_addr);
                mm_argtable_set_addr(at, 3, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 4, pn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, (cnt + 15u) >> 4, 128, 1, 1);
                mm_enc_barrier(ctx);

                // Fused Split-K reduce + Qwen3 BF16 RMSNorm (-1 dispatch, -1 barrier!)
                InkEmbedParams ep{cnt, H | (SK << 16u)};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_df2_norm16);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dflash2.hidden_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, df2_hctx.gpu_addr);
                mm_argtable_set_addr(at, 3, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, cnt, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                enc_nv(df2_taps_packed.gpu_addr, weights.dflash2.fc.w.gpu_addr, weights.dflash2.fc.s.gpu_addr,
                       df2_fcx.gpu_addr, cnt, H, 4u * H, 0xFFFFFFFFu, 0xFFFFFFFFu, weights.dflash2.fc.s2[0], 1.0f, 1.0f);
                mm_enc_barrier(ctx);
                InkEmbedParams ep{cnt, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_df2_norm16);
                mm_argtable_set_addr(at, 0, df2_fcx.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dflash2.hidden_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, df2_hctx.gpu_addr);
                mm_argtable_set_addr(at, 3, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, cnt, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            if (cnt <= 64u) {
                // Parallel 5-layer ctx_kv GEMM + 1 barrier + parallel 5-layer prep (cuts 8 barriers!)
                for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                    const auto& lw = weights.dflash2.layers[dl];
                    uint64_t kw_addr = lw.qkv.w.gpu_addr + 4096ull * (H / 2ull);
                    uint64_t ks_addr = lw.qkv.s.gpu_addr + 4096ull * (H / 16ull);
                    uint64_t dst_addr = df2_kv_tmp.gpu_addr + (uint64_t)dl * cnt * 2048ull * 2ull;
                    enc_nv(df2_hctx.gpu_addr, kw_addr, ks_addr, dst_addr, cnt, 2048u, H, 1024u, 0xFFFFFFFFu,
                           lw.qkv.s2[1], lw.qkv.s2[2], 1.0f);
                }
                mm_enc_barrier(ctx);
                for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                    const auto& lw = weights.dflash2.layers[dl];
                    uint64_t src_addr = df2_kv_tmp.gpu_addr + (uint64_t)dl * cnt * 2048ull * 2ull;
                    InkDf2PrepParams pp{cnt, 0u, DF2_HKV, 2048u, 0u, 0u, 1024u, DF2_RING, 1u, DF2_EPS, DF2_THETA, 0u,
                                        {base_pos + off}, {slot}};
                    uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
                    mm_enc_set_pipeline(ctx, p_df2_prep_batch);
                    mm_argtable_set_addr(at, 0, src_addr);
                    mm_argtable_set_addr(at, 1, lw.q_norm.gpu_addr);
                    mm_argtable_set_addr(at, 2, lw.k_norm.gpu_addr);
                    mm_argtable_set_addr(at, 3, df2_q.gpu_addr);
                    mm_argtable_set_addr(at, 4, df2_ctx_k[dl].gpu_addr);
                    mm_argtable_set_addr(at, 5, df2_ctx_v[dl].gpu_addr);
                    mm_argtable_set_addr(at, 6, pa);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, DF2_HKV, cnt, 1, 32, 1, 1);
                }
                mm_enc_barrier(ctx);
            } else {
                for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                    const auto& lw = weights.dflash2.layers[dl];
                    uint64_t kw_addr = lw.qkv.w.gpu_addr + 4096ull * (H / 2ull);
                    uint64_t ks_addr = lw.qkv.s.gpu_addr + 4096ull * (H / 16ull);
                    enc_nv(df2_hctx.gpu_addr, kw_addr, ks_addr, df2_kv_tmp.gpu_addr, cnt, 2048u, H, 1024u, 0xFFFFFFFFu,
                           lw.qkv.s2[1], lw.qkv.s2[2], 1.0f);
                    mm_enc_barrier(ctx);

                    InkDf2PrepParams pp{cnt, 0u, DF2_HKV, 2048u, 0u, 0u, 1024u, DF2_RING, 1u, DF2_EPS, DF2_THETA, 0u,
                                        {base_pos + off}, {slot}};
                    uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
                    mm_enc_set_pipeline(ctx, p_df2_prep_batch);
                    mm_argtable_set_addr(at, 0, df2_kv_tmp.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.q_norm.gpu_addr);
                    mm_argtable_set_addr(at, 2, lw.k_norm.gpu_addr);
                    mm_argtable_set_addr(at, 3, df2_q.gpu_addr);
                    mm_argtable_set_addr(at, 4, df2_ctx_k[dl].gpu_addr);
                    mm_argtable_set_addr(at, 5, df2_ctx_v[dl].gpu_addr);
                    mm_argtable_set_addr(at, 6, pa);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, DF2_HKV, cnt, 1, 32, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }
        }
        dsp_committed[slot] = base_pos + count;
    }

    // Unified Single-CB Batched Native NVFP4 DFlash2 GPU Forward + Selector Lattice
    double dflash2_run_gpu(const uint32_t* active_slots, const uint32_t* anchor_toks,
                           const uint32_t* anchor_pos, uint32_t n_active, uint32_t n_drafts) {
        auto t0 = std::chrono::steady_clock::now();
        uint32_t M_df2 = n_active * DF2_BLOCK;
        uint32_t m_tiles = (M_df2 + 15u) >> 4;
        uint32_t* ids_h = (uint32_t*)df2_ids.cpu_ptr;
        for (uint32_t s = 0; s < n_active; ++s) {
            ids_h[s * DF2_BLOCK] = anchor_toks[s];
            for (uint32_t j = 1u; j < DF2_BLOCK; ++j) ids_h[s * DF2_BLOCK + j] = DF2_MASK_TOK;
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        // Move 37 R7: Batched Multi-Slot DFlash2 Observe (packs 2..16 slots into ONE NVFP4 fc + 5L ctx_kv pass!)
        {
            uint32_t obs_slots = 0u, obs_rows = 0u, obs_stride = 0u;
            bool obs_can_batch = true;
            for (uint32_t ps = 0u; ps < MAX_SLOTS; ++ps) {
                if (!pending_obs_list[ps].valid) continue;
                if (obs_slots == 0u) obs_stride = pending_obs_list[ps].stride_m;
                else if (pending_obs_list[ps].stride_m != obs_stride) obs_can_batch = false;
                obs_slots++;
                obs_rows += pending_obs_list[ps].count;
            }
            if (obs_slots < 2u || obs_rows == 0u || obs_rows > DF2_OBS_CHUNK) obs_can_batch = false;
            if (obs_can_batch) {
                uint32_t* src_cpu = (uint32_t*)tok_ids_buf.cpu_ptr;
                uint32_t* pos_cpu = (uint32_t*)row_pos_buf.cpu_ptr;
                uint32_t* sl_cpu  = (uint32_t*)row_slot_buf.cpu_ptr;
                uint32_t idx = 0u;
                for (uint32_t ps = 0u; ps < MAX_SLOTS; ++ps) {
                    if (!pending_obs_list[ps].valid) continue;
                    PendingObs po = pending_obs_list[ps];
                    for (uint32_t k = 0u; k < po.count; ++k) {
                        src_cpu[idx] = po.row_off + k;
                        pos_cpu[idx] = po.base_pos + k;
                        sl_cpu[idx]  = po.slot;
                        idx++;
                    }
                    dsp_committed[po.slot] = po.base_pos + po.count;
                    if (po.base_pos + po.count > DF2_WIN && (po.base_pos + po.count - DF2_WIN) > df2_from[po.slot]) df2_from[po.slot] = po.base_pos + po.count - DF2_WIN;
                    pending_obs_list[ps].valid = false;
                }
                auto enc_nv_b = [&](uint64_t x_addr, uint64_t w_addr, uint64_t s_addr, uint64_t y_addr,
                                    uint32_t M, uint32_t N, uint32_t K, uint32_t sp1, uint32_t sp2,
                                    float s20, float s21, float s22) {
                    InkNvfp4Params np{M, N, K, sp1, sp2, 0u, s20, s21, s22, 0u};
                    uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                    const bool use_m64 = (M >= 33u);
                    mm_enc_set_pipeline(ctx, use_m64 ? p_gemm_nvfp4_bf16_nax_m64 : p_gemm_nvfp4_bf16_nax);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, w_addr);
                    mm_argtable_set_addr(at, 2, s_addr);
                    mm_argtable_set_addr(at, 3, y_addr);
                    mm_argtable_set_addr(at, 4, pn);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, use_m64 ? ((M + 63u) >> 6) : ((M + 15u) >> 4), 1, 128, 1, 1);
                };
                InkDf2PackParams pp{obs_rows, obs_stride, 0u, 0u};
                uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
                mm_enc_set_pipeline(ctx, p_df2_pack_taps_batch);
                mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
                mm_argtable_set_addr(at, 1, tok_ids_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, df2_taps_packed.gpu_addr);
                mm_argtable_set_addr(at, 3, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, obs_rows, 4, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                enc_nv_b(df2_taps_packed.gpu_addr, weights.dflash2.fc.w.gpu_addr, weights.dflash2.fc.s.gpu_addr,
                         df2_fcx.gpu_addr, obs_rows, H, 4u * H, 0xFFFFFFFFu, 0xFFFFFFFFu, weights.dflash2.fc.s2[0], 1.0f, 1.0f);
                mm_enc_barrier(ctx);

                InkEmbedParams ep{obs_rows, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_df2_norm16);
                mm_argtable_set_addr(at, 0, df2_fcx.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dflash2.hidden_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, df2_hctx.gpu_addr);
                mm_argtable_set_addr(at, 3, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, obs_rows, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                // Move 37 R10: Zero-RSS parallel 5-layer ctx_kv observe up to obs_rows<=512 (aliases idle 70MB in_proj_out, -8 barriers @ c16..c64!)
                const uint64_t kv_base = (obs_rows <= 64u) ? df2_kv_tmp.gpu_addr : in_proj_out.gpu_addr;
                for (uint32_t dl = 0u; dl < DF2_LAYERS; ++dl) {
                    const auto& lw = weights.dflash2.layers[dl];
                    uint64_t kw_addr = lw.qkv.w.gpu_addr + 4096ull * (H / 2ull);
                    uint64_t ks_addr = lw.qkv.s.gpu_addr + 4096ull * (H / 16ull);
                    uint64_t dst_addr = kv_base + (uint64_t)dl * obs_rows * 2048ull * 2ull;
                    enc_nv_b(df2_hctx.gpu_addr, kw_addr, ks_addr, dst_addr, obs_rows, 2048u, H, 1024u, 0xFFFFFFFFu,
                             lw.qkv.s2[1], lw.qkv.s2[2], 1.0f);
                }
                mm_enc_barrier(ctx);
                for (uint32_t dl = 0u; dl < DF2_LAYERS; ++dl) {
                    const auto& lw = weights.dflash2.layers[dl];
                    uint64_t src_addr = kv_base + (uint64_t)dl * obs_rows * 2048ull * 2ull;
                    InkDf2PrepParams pobs{obs_rows, 0u, DF2_HKV, 2048u, 0u, 0u, 1024u, DF2_RING, 1u, DF2_EPS, DF2_THETA, 0u, {}, {}};
                    uint64_t po = mm_push_constants(ctx, &pobs, sizeof(pobs));
                    mm_enc_set_pipeline(ctx, p_df2_prep_obs_batch);
                    mm_argtable_set_addr(at, 0, src_addr);
                    mm_argtable_set_addr(at, 1, lw.k_norm.gpu_addr);
                    mm_argtable_set_addr(at, 2, row_pos_buf.gpu_addr);
                    mm_argtable_set_addr(at, 3, row_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 4, df2_ctx_k[dl].gpu_addr);
                    mm_argtable_set_addr(at, 5, df2_ctx_v[dl].gpu_addr);
                    mm_argtable_set_addr(at, 6, po);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, DF2_HKV, obs_rows, 1, 32, 1, 1);
                }
                mm_enc_barrier(ctx);
            } else {
                for (uint32_t ps = 0; ps < MAX_SLOTS; ++ps) {
                    if (!pending_obs_list[ps].valid) continue;
                    PendingObs po = pending_obs_list[ps];
                    pending_obs_list[ps].valid = false;
                    encode_dflash2_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
                }
            }
        }

        // 1. Fused Target Embed + embed_norm -> df2_R (F32) + Layer-0 input_layernorm -> df2_x (BF16)
        {
            InkEmbedParams ep{M_df2, H};
            uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_df2_embed_norm);
            mm_argtable_set_addr(at, 0, df2_ids.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.dflash2.layers[0].input_layernorm.gpu_addr);
            mm_argtable_set_addr(at, 4, df2_R.gpu_addr);
            mm_argtable_set_addr(at, 5, df2_x.gpu_addr);
            mm_argtable_set_addr(at, 6, pe);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_df2, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        InkDf2PrepParams pp_blk{DF2_BLOCK, DF2_HQ, DF2_HKV, 6144u, 0u, 4096u, 5120u, DF2_RING, n_active,
                                DF2_EPS, DF2_THETA, 0u, {}, {}};
        InkDf2AttnParams ap_blk{n_active, DF2_WIN, DF2_RING, 0u, {}, {}, {}};
        for (uint32_t s = 0; s < n_active; ++s) {
            pp_blk.blk_pos[s]    = anchor_pos[s];
            pp_blk.blk_slot[s]   = active_slots[s];
            ap_blk.blk_anchor[s] = anchor_pos[s];
            ap_blk.blk_from[s]   = df2_from[active_slots[s]];
            ap_blk.blk_slot[s]   = active_slots[s];
        }
        uint64_t p_prep = mm_push_constants(ctx, &pp_blk, sizeof(pp_blk));
        uint64_t p_attn = mm_push_constants(ctx, &ap_blk, sizeof(ap_blk));

        auto enc_nv_m16 = [&](uint64_t x_addr, const NVFP4Mat& mat, uint64_t y_addr, uint32_t M, uint32_t N, uint32_t K) {
            InkNvfp4Params np{M, N, K, mat.split1, mat.split2, 0u, mat.s2[0], mat.s2[1], mat.s2[2], 0u};
            uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
            const bool use_m64 = (M >= 33u);
            mm_enc_set_pipeline(ctx, use_m64 ? p_gemm_nvfp4_bf16_nax_m64 : p_gemm_nvfp4_bf16_nax);
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, mat.w.gpu_addr);
            mm_argtable_set_addr(at, 2, mat.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_addr);
            mm_argtable_set_addr(at, 4, pn);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, use_m64 ? ((M + 63u) >> 6) : ((M + 15u) >> 4), 1, 128, 1, 1);
        };
        auto enc_nv_sk = [&](uint64_t x_addr, const NVFP4Mat& mat, uint64_t y_part, uint32_t M, uint32_t N, uint32_t K, uint32_t sk) -> uint32_t {
            const bool use_m64 = (M >= 33u);
            const uint32_t eff_sk = (use_m64 && M >= 128u) ? 1u : ((use_m64 && sk > 2u) ? 2u : sk);
            InkNvfp4Params np{M, N, K, mat.split1, mat.split2, eff_sk, mat.s2[0], mat.s2[1], mat.s2[2], 0u};
            uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
            mm_enc_set_pipeline(ctx, use_m64 ? p_gemm_nvfp4_bf16_nax_m64 : p_gemm_nvfp4_nax_sk);
            mm_argtable_set_addr(at, 0, x_addr);
            mm_argtable_set_addr(at, 1, mat.w.gpu_addr);
            mm_argtable_set_addr(at, 2, mat.s.gpu_addr);
            mm_argtable_set_addr(at, 3, y_part);
            mm_argtable_set_addr(at, 4, pn);
            mm_enc_set_argtable(ctx, at);
            if (use_m64) {
                mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, eff_sk, (M + 63u) >> 6, 128, 1, 1);
            } else {
                mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, eff_sk, (M + 15u) >> 4, 128, 1, 1);
            }
            return eff_sk;
        };

        // 2. 5 Native NVFP4 Dynamic-Conv Bidirectional Transformer Layers!
        for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
            const auto& lw = weights.dflash2.layers[dl];

            // Attention conv prepare: D = x @ attn_conv_proj^T [576, 2304] -> conv0 -> xc
            encode_bf16_linear(df2_x.gpu_addr, lw.attn_conv_proj.gpu_addr, df2_dyn.gpu_addr, M_df2, 576u, H, false);
            mm_enc_barrier(ctx);
            {
                InkDf2ConvParams cp{M_df2, H, DF2_BLOCK, DF2_CONV_G, 0u, 0u, 0u, 0u};
                uint64_t pc = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_df2_conv0);
                mm_argtable_set_addr(at, 0, df2_x.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.attn_conv_base.gpu_addr);
                mm_argtable_set_addr(at, 3, df2_xc.gpu_addr);
                mm_argtable_set_addr(at, 4, pc);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 255u) / 256u, M_df2, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // Stacked QKV [6144, 2304] NVFP4 -> Q/K RMSNorm+RoPE + KV ring scatter -> Block-Shared Attn
            enc_nv_m16(df2_xc.gpu_addr, lw.qkv, df2_qkv.gpu_addr, M_df2, 6144u, H);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_df2_prep_batch);
            mm_argtable_set_addr(at, 0, df2_qkv.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.q_norm.gpu_addr);
            mm_argtable_set_addr(at, 2, lw.k_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_q.gpu_addr);
            mm_argtable_set_addr(at, 4, df2_ctx_k[dl].gpu_addr);
            mm_argtable_set_addr(at, 5, df2_ctx_v[dl].gpu_addr);
            mm_argtable_set_addr(at, 6, p_prep);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, DF2_HQ + DF2_HKV, DF2_BLOCK, n_active, 32, 1, 1);
            mm_enc_barrier(ctx);

            if (n_active >= 4u) {
                mm_enc_set_pipeline(ctx, p_df2_attn_batch_gqa4);
                mm_argtable_set_addr(at, 0, df2_q.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_ctx_k[dl].gpu_addr);
                mm_argtable_set_addr(at, 2, df2_ctx_v[dl].gpu_addr);
                mm_argtable_set_addr(at, 3, df2_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 4, p_attn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active * DF2_HKV, 1, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_df2_attn_batch);
                mm_argtable_set_addr(at, 0, df2_q.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_ctx_k[dl].gpu_addr);
                mm_argtable_set_addr(at, 2, df2_ctx_v[dl].gpu_addr);
                mm_argtable_set_addr(at, 3, df2_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 4, p_attn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active * DF2_HQ, 1, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx);

            // O_proj [2304, 4096] SK=2 (or BM=64 SK=1 at M>=64!) -> Fused SK-reduce + conv(side=1) + res_add + post_attention_layernorm!
            const uint32_t sk_o = enc_nv_sk(df2_attn_out.gpu_addr, lw.o_proj, sk_partial.gpu_addr, M_df2, H, 4096u, 2u);
            mm_enc_barrier(ctx);
            {
                InkDf2ConvParams cp{M_df2, H, DF2_BLOCK, DF2_CONV_G, sk_o, 0u, 0u, 0u};
                uint64_t pc = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_df2_conv1_norm);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.attn_conv_base.gpu_addr);
                mm_argtable_set_addr(at, 3, df2_R.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.post_attention_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 5, df2_x.gpu_addr);
                mm_argtable_set_addr(at, 6, pc);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_df2, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // MLP conv prepare: D = x @ mlp_conv_proj^T [576, 2304] -> conv0 -> xc
            encode_bf16_linear(df2_x.gpu_addr, lw.mlp_conv_proj.gpu_addr, df2_dyn.gpu_addr, M_df2, 576u, H, false);
            mm_enc_barrier(ctx);
            {
                InkDf2ConvParams cp{M_df2, H, DF2_BLOCK, DF2_CONV_G, 0u, 0u, 0u, 0u};
                uint64_t pc = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_df2_conv0);
                mm_argtable_set_addr(at, 0, df2_x.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.mlp_conv_base.gpu_addr);
                mm_argtable_set_addr(at, 3, df2_xc.gpu_addr);
                mm_argtable_set_addr(at, 4, pc);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 255u) / 256u, M_df2, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            // Stacked Gate|Up [13824, 2304] NVFP4 -> SiLU -> Down_proj [2304, 6912] SK=4 -> Fused conv1+res+next_norm!
            enc_nv_m16(df2_xc.gpu_addr, lw.gu, df2_gu.gpu_addr, M_df2, 2u * DF2_INTER, H);
            mm_enc_barrier(ctx);
            {
                uint32_t cnt = M_df2 * DF2_INTER;
                InkElemParams ep{cnt, DF2_INTER};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_df2_silu);
                mm_argtable_set_addr(at, 0, df2_gu.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_act.gpu_addr);
                mm_argtable_set_addr(at, 2, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (cnt + 255u) >> 8, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            const uint32_t sk_d = enc_nv_sk(df2_act.gpu_addr, lw.down_proj, sk_partial.gpu_addr, M_df2, H, DF2_INTER, 4u);
            mm_enc_barrier(ctx);
            {
                uint64_t next_norm_addr = (dl + 1u < DF2_LAYERS)
                    ? weights.dflash2.layers[dl + 1u].input_layernorm.gpu_addr
                    : weights.dflash2.norm.gpu_addr;
                InkDf2ConvParams cp{M_df2, H, DF2_BLOCK, DF2_CONV_G, sk_d, 0u, 0u, 0u};
                uint64_t pc = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_df2_conv1_norm);
                mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 1, df2_dyn.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.mlp_conv_base.gpu_addr);
                mm_argtable_set_addr(at, 3, df2_R.gpu_addr);
                mm_argtable_set_addr(at, 4, next_norm_addr);
                mm_argtable_set_addr(at, 5, df2_x.gpu_addr);
                mm_argtable_set_addr(at, 6, pc);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_df2, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 3. Compact draft rows (1..n_drafts per active block) -> parallel 32K Shortlist Head + Selector HidProj!
        uint32_t head_rows = n_active * n_drafts;
        uint64_t head_in_addr = (n_active == 1u) ? (df2_x.gpu_addr + (uint64_t)H * 2ull) : df2_head_in.gpu_addr;
        if (n_active > 1u) {
            InkElemParams ep{n_drafts, H};
            uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_df2_gather_head_in);
            mm_argtable_set_addr(at, 0, df2_x.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_head_in.gpu_addr);
            mm_argtable_set_addr(at, 2, pe);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, head_rows, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        if ((use_df2_bf16_head && head_rows < df2_q4_batch_min) || !use_q4_draft_head) {
            InkGemmParams gp{head_rows, DF2_SHORTLIST, H, 0u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            const bool use_m32 = (head_rows >= 17u);
            mm_enc_set_pipeline(ctx, use_m32 ? p_unembed_nax_m32 : p_unembed_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dflash2.shortlist_bf16.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_short_logits.gpu_addr);
            mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (DF2_SHORTLIST + 63u) >> 6, use_m32 ? ((head_rows + 31u) >> 5) : ((head_rows + 15u) >> 4), 1, 128, 1, 1);
        } else {
            InkQ4Params qp{head_rows, DF2_SHORTLIST, H, 0u};
            uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
            const bool use_q4_bk128 = (head_rows >= 48u);
            mm_enc_set_pipeline(ctx, use_q4_bk128 ? p_gemm_q4_f32_r10_m64_bk128 : p_gemm_q4_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dflash2.q4_shortlist.w.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.dflash2.q4_shortlist.s.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.dflash2.q4_shortlist.b.gpu_addr);
            mm_argtable_set_addr(at, 4, df2_short_logits.gpu_addr);
            mm_argtable_set_addr(at, 5, pq);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (DF2_SHORTLIST + 63u) >> 6, use_q4_bk128 ? ((head_rows + 63u) >> 6) : ((head_rows + 15u) >> 4), 1, use_q4_bk128 ? 256 : 128, 1, 1);
        }
        // Selector hidden projection runs in parallel with 32K head (same input, disjoint output!)
        enc_nv_m16(head_in_addr, weights.dflash2.hid_proj, df2_sel_h.gpu_addr, head_rows, DF2_RANK, H);
        mm_enc_barrier(ctx);

        // 4. Sharded Top-16 over 32,768 shortlist logits -> exact real vocab IDs (df2_uv, df2_ui)
        {
            InkDf2TopkParams tp{DF2_SHORTLIST, 16u, 0u, 0u};
            uint64_t pt = mm_push_constants(ctx, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx, p_df2_topk16_p1);
            mm_argtable_set_addr(at, 0, df2_short_logits.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dflash2.shortlist_ids.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_topk_tmp_v.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_topk_tmp_i.gpu_addr);
            mm_argtable_set_addr(at, 4, pt);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 16, head_rows, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_df2_topk16_p2);
            mm_argtable_set_addr(at, 0, df2_topk_tmp_v.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_topk_tmp_i.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_uv.gpu_addr);
            mm_argtable_set_addr(at, 3, df2_ui.gpu_addr);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, head_rows, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 5. Native NVFP4 Rank-256 Selector Transition Lattice [n_active, 7, 16, 16]!
        {
            InkDf2EdgesParams ep{n_active, n_drafts, VOCAB, DF2_SOFTCAP,
                                 weights.dflash2.pred_cb.s2[0], weights.dflash2.succ_cb.s2[0],
                                 0u, 0u, {}};
            for (uint32_t s = 0; s < n_active; ++s) ep.anchor_tok[s] = anchor_toks[s];
            uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_df2_edges_nvfp4);
            mm_argtable_set_addr(at, 0, df2_uv.gpu_addr);
            mm_argtable_set_addr(at, 1, df2_ui.gpu_addr);
            mm_argtable_set_addr(at, 2, df2_sel_h.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.dflash2.pred_cb.w.gpu_addr);
            mm_argtable_set_addr(at, 4, weights.dflash2.pred_cb.s.gpu_addr);
            mm_argtable_set_addr(at, 5, weights.dflash2.succ_cb.w.gpu_addr);
            mm_argtable_set_addr(at, 6, weights.dflash2.succ_cb.s.gpu_addr);
            mm_argtable_set_addr(at, 7, df2_edge_probs.gpu_addr);
            mm_argtable_set_addr(at, 8, df2_edge_logits.gpu_addr);
            mm_argtable_set_addr(at, 9, pe);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 16, n_drafts, n_active, 32, 1, 1);
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        double prop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats.dspark_prop_ms += prop_ms;
        return prop_ms;
    }

    // Legacy host path extractor wrapper (used by profile_breakdown)
    double dflash2_propose_batch(const uint32_t* active_slots, const uint32_t* anchor_toks,
                                 const uint32_t* anchor_pos, uint32_t n_active, uint32_t n_drafts,
                                 uint32_t out_drafts[MAX_SLOTS][8], float out_confs[MAX_SLOTS][8],
                                 uint32_t tree_br = 1u) {
        double prop_ms = dflash2_run_gpu(active_slots, anchor_toks, anchor_pos, n_active, n_drafts);
        const uint32_t* ui = (const uint32_t*)df2_ui.cpu_ptr;
        const float* probs = (const float*)df2_edge_probs.cpu_ptr;
        auto p_at = [&](uint32_t blk, uint32_t e, uint32_t prev_idx, uint32_t c) -> float {
            return probs[(((size_t)blk * 7u + e) * 16u + prev_idx) * 16u + c];
        };

        if (n_active == 1u && tree_br >= 2u) {
            uint32_t order[16];
            for (uint32_t c = 0; c < 16u; ++c) order[c] = c;
            std::sort(order, order + 16u, [&](uint32_t a, uint32_t b) {
                return p_at(0u, 0u, 0u, a) > p_at(0u, 0u, 0u, b);
            });
            uint32_t n_picked = 0u;
            for (uint32_t oi = 0u; oi < 16u && n_picked < tree_br; ++oi) {
                uint32_t c0 = order[oi];
                uint32_t tok0 = ui[c0];
                if (tok0 >= VOCAB) continue;
                bool dup = false;
                for (uint32_t pb = 0u; pb < n_picked; ++pb) if (out_drafts[pb][0] == tok0) dup = true;
                if (dup) continue;
                out_drafts[n_picked][0] = tok0;
                out_confs[n_picked][0]  = p_at(0u, 0u, 0u, c0);
                uint32_t prev_c = c0;
                for (uint32_t e = 1u; e < n_drafts; ++e) {
                    uint32_t best_c = 0u;
                    float best_p = -1.0f;
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        uint32_t tok = ui[e * 16u + c];
                        float pr = p_at(0u, e, prev_c, c);
                        if (tok < VOCAB && pr > best_p) { best_p = pr; best_c = c; }
                    }
                    out_drafts[n_picked][e] = ui[e * 16u + best_c];
                    out_confs[n_picked][e]  = std::max(best_p, 0.0f);
                    prev_c = best_c;
                }
                n_picked++;
            }
        } else {
            for (uint32_t s = 0; s < n_active; ++s) {
                uint32_t prev_c = 0u;
                for (uint32_t e = 0u; e < n_drafts; ++e) {
                    uint32_t best_c = 0u;
                    float best_p = -1.0f;
                    uint32_t row_u = (s * n_drafts + e) * 16u;
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        uint32_t tok = ui[row_u + c];
                        float pr = p_at(s, e, prev_c, c);
                        if (tok < VOCAB && pr > best_p) { best_p = pr; best_c = c; }
                    }
                    out_drafts[s][e] = ui[row_u + best_c];
                    out_confs[s][e]  = std::max(best_p, 0.0f);
                    prev_c = best_c;
                }
            }
        }
        return prop_ms;
    }

    void encode_dspark_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        size_t slot_off = (size_t)slot * HKV * SWA_WIN * HD * 2ull;
        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            const auto& lw = weights.dspark.layers[dl];
            InkDsparkFuseParams fp{count, stride_m, row_off, DSP_N_TAPS};
            uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_dsp_fuse);
            mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.alpha[dl].gpu_addr);
            mm_argtable_set_addr(at, 2, lw.dflare_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_ctx_mixed.gpu_addr);
            mm_argtable_set_addr(at, 4, p_f);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, count, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            encode_bf16_linear(dsp_ctx_mixed.gpu_addr, lw.kv_ctx.gpu_addr, dsp_ctx_kv_raw.gpu_addr, count, 2048u, H);
            mm_enc_barrier(ctx);

            InkDsparkSplitParams sp{count, 1u};
            uint64_t p_s = mm_push_constants(ctx, &sp, sizeof(sp));
            mm_enc_set_pipeline(ctx, p_dsp_split_qkv);
            mm_argtable_set_addr(at, 0, dsp_ctx_kv_raw.gpu_addr);
            mm_argtable_set_addr(at, 1, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_ctx_v_tmp.gpu_addr);
            mm_argtable_set_addr(at, 4, p_s);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (count * 2048u + 255u) / 256u, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            InkDsparkQkvParams qp{count, base_pos, SWA_WIN, 1u, 0u, {}};
            uint64_t p_q = mm_push_constants(ctx, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
            mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
            mm_argtable_set_addr(at, 1, dsp_ctx_k_tmp.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_ctx_v_tmp.gpu_addr);
            mm_argtable_set_addr(at, 3, lw.q_norm.gpu_addr);
            mm_argtable_set_addr(at, 4, lw.k_norm_ctx.gpu_addr);
            mm_argtable_set_addr(at, 5, dsp_ctx_k[dl].gpu_addr + slot_off);
            mm_argtable_set_addr(at, 6, dsp_ctx_v[dl].gpu_addr + slot_off);
            mm_argtable_set_addr(at, 7, p_q);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, count * 8u, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // Update dsp_f_rnn[slot] using alpha[3] (markov_head)
        {
            InkDsparkFuseParams fp{1u, stride_m, row_off + count - 1u, DSP_N_TAPS};
            uint64_t p_f = mm_push_constants(ctx, &fp, sizeof(fp));
            mm_enc_set_pipeline(ctx, p_dsp_fuse);
            mm_argtable_set_addr(at, 0, capture_taps.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.alpha[3].gpu_addr);
            mm_argtable_set_addr(at, 2, weights.dspark.mk_dflare_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_f_rnn[slot].gpu_addr);
            mm_argtable_set_addr(at, 4, p_f);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
        }
        dsp_committed[slot] = base_pos + count;
    }

    void flush_pending_observe() {
        bool any = false;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) if (pending_obs_list[s].valid) any = true;
        if (!any) return;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (!pending_obs_list[s].valid) continue;
            PendingObs po = pending_obs_list[s];
            pending_obs_list[s].valid = false;
            if (weights.dflash2.loaded) encode_dflash2_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            else                        encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            mm_enc_barrier(ctx);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        stats.dspark_obs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void dspark_observe(uint32_t slot, uint32_t base_pos, uint32_t stride_m, uint32_t row_off, uint32_t count) {
        if (!has_drafter() || count == 0u) return;
        auto t0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        if (weights.dflash2.loaded) encode_dflash2_observe(slot, base_pos, stride_m, row_off, count);
        else                        encode_dspark_observe(slot, base_pos, stride_m, row_off, count);
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        stats.dspark_obs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Unified Single-CB Batched DSpark Propose for 1..4 active streams!
    // Shares ONE weight pass of all 3 Q4 DSpark layers + Q4 unembed across ALL active streams!
    double dspark_propose_batch(const uint32_t* active_slots, const uint32_t* anchor_toks,
                                const uint32_t* anchor_pos, uint32_t n_active, uint32_t n_drafts,
                                uint32_t out_drafts[MAX_SLOTS][8], float out_confs[MAX_SLOTS][8],
                                uint32_t tree_br = 1u) {
        auto t0 = std::chrono::steady_clock::now();
        uint32_t M_dsp = n_active * DSP_BLOCK;
        for (uint32_t s = 0; s < n_active; ++s) {
            ((uint32_t*)tok_ids_buf.cpu_ptr)[s] = anchor_toks[s];
            std::memset((uint8_t*)dsp_rnn_state.cpu_ptr + (size_t)s * DSP_RANK * 2ull, 0, DSP_RANK * 2u);
            ((uint32_t*)dsp_draft_toks.cpu_ptr)[s * 8u] = anchor_toks[s];
        }

        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        // Pipelined observe from previous verify cycle inside the SAME command buffer!
        for (uint32_t ps = 0; ps < MAX_SLOTS; ++ps) {
            if (!pending_obs_list[ps].valid) continue;
            PendingObs po = pending_obs_list[ps];
            pending_obs_list[ps].valid = false;
            encode_dspark_observe(po.slot, po.base_pos, po.stride_m, po.row_off, po.count);
            mm_enc_barrier(ctx);
        }

        {
            InkEmbedParams ep{n_active, H};
            uint64_t pa = mm_push_constants(ctx, &ep, sizeof(ep));
            mm_enc_set_pipeline(ctx, p_embed_norm);
            mm_argtable_set_addr(at, 0, tok_ids_buf.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.embed_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, dsp_anchor_emb.gpu_addr);
            mm_argtable_set_addr(at, 4, pa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_dsp_init_blk);
            mm_argtable_set_addr(at, 0, dsp_anchor_emb.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.mask_embed.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_x.gpu_addr);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        uint32_t m_tiles = (M_dsp + 15u) >> 4;
        auto enc_dsp_lin = [&](uint64_t x_addr, const ergo::Slice& bf_w, const Q4Mat& q4_w, uint64_t y_addr, uint32_t N, uint32_t K) {
            if (use_q4_dspark_layers) {
                if (N <= 2304u && K >= 3072u) {
                    uint32_t SK = (K >= 6144u) ? 4u : 2u;
                    InkQ4Params qp{M_dsp, N, K, SK};
                    uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                    mm_enc_barrier(ctx);

                    InkGemmParams rp{M_dsp, N, SK, 0u};
                    uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                    mm_enc_set_pipeline(ctx, p_sk_reduce);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr);
                    mm_argtable_set_addr(at, 1, y_addr);
                    mm_argtable_set_addr(at, 2, pr);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (M_dsp * N + 255u) >> 8, 1, 1, 256, 1, 1);
                } else {
                    InkQ4Params qp{M_dsp, N, K, 0};
                    uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                    mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                    mm_argtable_set_addr(at, 0, x_addr);
                    mm_argtable_set_addr(at, 1, q4_w.w.gpu_addr);
                    mm_argtable_set_addr(at, 2, q4_w.s.gpu_addr);
                    mm_argtable_set_addr(at, 3, q4_w.b.gpu_addr);
                    mm_argtable_set_addr(at, 4, y_addr);
                    mm_argtable_set_addr(at, 5, pq);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                }
            } else {
                encode_bf16_linear(x_addr, bf_w.gpu_addr, y_addr, M_dsp, N, K);
            }
        };

        size_t slot0_off = (n_active == 1u) ? ((size_t)active_slots[0] * HKV * SWA_WIN * HD * 2ull) : 0ull;
        InkDsparkQkvParams qp_blk{M_dsp, anchor_pos[0], 0u, 0u, (n_active > 1u) ? 1u : 0u, {}};
        InkDsparkAttnParams ap_blk{DSP_BLOCK, dsp_committed[active_slots[0]], SWA_WIN, SWA_WIN - 1u, n_active, {}, {}};
        for (uint32_t s = 0; s < n_active; ++s) {
            qp_blk.slot_base_pos[s] = anchor_pos[s];
            ap_blk.slot_committed[s] = dsp_committed[active_slots[s]];
            ap_blk.slot_phys[s] = active_slots[s];
        }

        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
            const auto& lw = weights.dspark.layers[dl];
            if (dl == 0u) {
                InkNormParams np{M_dsp, H, 0u, 2u};
                uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                mm_enc_set_pipeline(ctx, p_rms_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.input_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, pn);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            enc_dsp_lin(dsp_norm.gpu_addr, lw.qkv_blk, lw.q4_qkv_blk, dsp_qkv_raw.gpu_addr, 5120u, H);
            mm_enc_barrier(ctx);
            {
                // Move 37 R3: Fused Split-QKV + Q/K RMSNorm+RoPE + V copy in 1 dispatch (deletes 5 p_dsp_split_qkv + 5 barriers!)
                InkDsparkQkvParams qp_fused = qp_blk;
                qp_fused.mode = 2u;
                uint64_t pq = mm_push_constants(ctx, &qp_fused, sizeof(qp_fused));
                mm_enc_set_pipeline(ctx, p_dsp_qkv_rope);
                mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_qkv_raw.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, lw.k_norm.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_ctx_k[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 6, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 7, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp * 40u, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }

            {
                uint64_t pa = mm_push_constants(ctx, &ap_blk, sizeof(ap_blk));
                mm_enc_set_pipeline(ctx, p_dsp_attn);
                mm_argtable_set_addr(at, 0, dsp_q.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_k.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_v.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_ctx_k[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 4, dsp_ctx_v[dl].gpu_addr + slot0_off);
                mm_argtable_set_addr(at, 5, dsp_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active * 24u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            if (use_q4_dspark_layers) {
                constexpr uint32_t SK = 2u;
                InkQ4Params qp{M_dsp, H, 3072u, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_attn_out.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_o_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_o_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_o_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkElemParams ep{M_dsp, SK};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm_sk);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.post_attention_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                enc_dsp_lin(dsp_attn_out.gpu_addr, lw.o_proj, lw.q4_o_proj, dsp_delta.gpu_addr, H, 3072u);
                mm_enc_barrier(ctx);
                InkElemParams ep{M_dsp, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_delta.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.post_attention_layernorm.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            enc_dsp_lin(dsp_norm.gpu_addr, lw.gate_proj, lw.q4_gate_proj, dsp_gate.gpu_addr, DSP_INTER, H);
            enc_dsp_lin(dsp_norm.gpu_addr, lw.up_proj, lw.q4_up_proj, dsp_up.gpu_addr, DSP_INTER, H);
            mm_enc_barrier(ctx);
            {
                uint32_t cnt = M_dsp * DSP_INTER;
                InkElemParams ep{cnt, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_swiglu);
                mm_argtable_set_addr(at, 0, dsp_gate.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_up.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_swiglu.gpu_addr);
                mm_argtable_set_addr(at, 3, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (cnt + 255u) / 256u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            uint64_t next_norm_addr = (dl + 1u < DSP_LAYERS)
                ? weights.dspark.layers[dl + 1u].input_layernorm.gpu_addr
                : weights.dspark.norm.gpu_addr;
            if (use_q4_dspark_layers) {
                constexpr uint32_t SK = 4u;
                InkQ4Params qp{M_dsp, H, DSP_INTER, SK};
                uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                mm_argtable_set_addr(at, 0, dsp_swiglu.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.q4_down_proj.w.gpu_addr);
                mm_argtable_set_addr(at, 2, lw.q4_down_proj.s.gpu_addr);
                mm_argtable_set_addr(at, 3, lw.q4_down_proj.b.gpu_addr);
                mm_argtable_set_addr(at, 4, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 5, pq);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, SK, m_tiles, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkElemParams ep{M_dsp, SK};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm_sk);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, sk_partial.gpu_addr);
                mm_argtable_set_addr(at, 2, next_norm_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                enc_dsp_lin(dsp_swiglu.gpu_addr, lw.down_proj, lw.q4_down_proj, dsp_delta.gpu_addr, H, DSP_INTER);
                mm_enc_barrier(ctx);
                InkElemParams ep{M_dsp, H};
                uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                mm_enc_set_pipeline(ctx, p_dsp_res_norm);
                mm_argtable_set_addr(at, 0, dsp_x.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_delta.gpu_addr);
                mm_argtable_set_addr(at, 2, next_norm_addr);
                mm_argtable_set_addr(at, 3, dsp_norm.gpu_addr);
                mm_argtable_set_addr(at, 4, pe);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, M_dsp, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 3. Base logits: compact active draft rows [s*8 + 1 .. s*8 + n_drafts] into dsp_x when n_active > 1!
        // For c4 k=4: 4*4 = 16 rows -> 1 SINGLE BM=16 NAX tile on q4_unembed (2x less DRAM than 32 rows!)
        uint64_t head_in_addr = (n_active == 1u) ? (dsp_norm.gpu_addr + (uint64_t)H * 2ull) : dsp_x.gpu_addr;
        uint32_t head_rows    = n_active * n_drafts;
        if (n_active > 1u) {
            for (uint32_t s = 0; s < n_active; ++s) {
                mm_enc_copy_buf(ctx, dsp_norm.buf, dsp_norm.offset + ((size_t)s * DSP_BLOCK + 1ull) * H * 2ull,
                                dsp_x.buf, dsp_x.offset + (size_t)s * n_drafts * H * 2ull,
                                (size_t)n_drafts * H * 2ull);
            }
            mm_enc_barrier(ctx);
        }
        if (use_q4_draft_head) {
            InkQ4Params qp{head_rows, VOCAB, H, 0};
            uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
            mm_enc_set_pipeline(ctx, p_gemm_q4_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
            mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr);
            mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
            mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 5, pq);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            InkGemmParams gp{head_rows, VOCAB, H, 0u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_base_logits.gpu_addr);
            mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 4. Precompute kappa_y & kappa_f for all active streams
        {
            InkGemmParams gpy{head_rows, 768u, H, 2u};
            uint64_t pgy = mm_push_constants(ctx, &gpy, sizeof(gpy));
            mm_enc_set_pipeline(ctx, p_unembed_nax);
            mm_argtable_set_addr(at, 0, head_in_addr);
            mm_argtable_set_addr(at, 1, weights.dspark.mk_rnn_w_y.gpu_addr);
            mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
            mm_argtable_set_addr(at, 3, pgy);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, (768u + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);

            for (uint32_t s = 0; s < n_active; ++s) {
                InkGemmParams gpf{1u, 768u, H, 2u};
                uint64_t pgf = mm_push_constants(ctx, &gpf, sizeof(gpf));
                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                mm_argtable_set_addr(at, 0, dsp_f_rnn[active_slots[s]].gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_rnn_w_f.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_f.gpu_addr + (uint64_t)s * 768ull * 4ull);
                mm_argtable_set_addr(at, 3, pgf);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (768u + 7u) >> 3, 1, 1, 64, 1, 1);
            }
            mm_enc_barrier(ctx);
        }

        // 5. Fast Autoregressive Markov RNN head for all active streams (or Zero-Extra-Transformer-Pass Multi-Branch Tree!)
        uint32_t n_groups = (VOCAB + 255u) / 256u;
        const bool do_tree = (n_active == 1u && tree_br >= 2u && (use_q4_markov || use_q8_markov));
        if (do_tree) {
            {
                InkMarkovRnnParams rp{0u, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, 0u, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4_top4);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_top4);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_top4);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 6, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            uint32_t packed_pad = (tree_br & 0xFu) | 0x1000u;
            // Roll out secondary branches only up to step 3 (depth 4); steps 4..n_drafts-1 run single-stream ns=1 on Branch 0!
            uint32_t br_steps = std::min<uint32_t>(n_drafts, 4u);
            for (uint32_t step = 1u; step < br_steps; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, packed_pad};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast_batch);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, tree_br, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, packed_pad};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_batch);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, tree_br, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            for (uint32_t step = br_steps; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else if (n_active > 1u && (use_q4_markov || use_q8_markov)) {
            // Move 37 Batched Multi-Stream Q4/Q8 Markov Head: reads fold_w ONCE per step across ALL n_active streams!
            uint32_t packed_pad = (n_active & 0xFu) | (n_drafts << 4);
            for (uint32_t step = 0u; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, n_drafts, n_active};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast_batch);
                mm_argtable_set_addr(at, 0, dsp_rnn_state.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_kappa_y.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_kappa_f.gpu_addr);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, n_active, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, packed_pad};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8_batch);
                    mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                }
                mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce_batch);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dsp_draft_toks.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_draft_conf.gpu_addr);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else for (uint32_t s = 0; s < n_active; ++s) {
            uint64_t row_skip = (uint64_t)s * n_drafts;
            uint64_t bl_s = dsp_base_logits.gpu_addr + row_skip * VOCAB * 4ull;
            uint64_t ky_s = dsp_kappa_y.gpu_addr + row_skip * 768ull * 4ull;
            uint64_t kf_s = dsp_kappa_f.gpu_addr + (uint64_t)s * 768ull * 4ull;
            uint64_t st_s = dsp_rnn_state.gpu_addr + (uint64_t)s * DSP_RANK * 2ull;
            uint64_t dt_s = dsp_draft_toks.gpu_addr + (uint64_t)s * 8ull * 4ull;
            uint64_t dc_s = dsp_draft_conf.gpu_addr + (uint64_t)s * 8ull * 4ull;

            for (uint32_t step = 0u; step < n_drafts; ++step) {
                InkMarkovRnnParams rp{step, 1u, 0u, 0u};
                uint64_t pr = mm_push_constants(ctx, &rp, sizeof(rp));
                mm_enc_set_pipeline(ctx, p_dsp_rnn_fast);
                mm_argtable_set_addr(at, 0, st_s);
                mm_argtable_set_addr(at, 1, weights.dspark.mk_w1.gpu_addr);
                mm_argtable_set_addr(at, 2, ky_s);
                mm_argtable_set_addr(at, 3, kf_s);
                mm_argtable_set_addr(at, 4, weights.dspark.mk_rnn_w_sm.gpu_addr);
                mm_argtable_set_addr(at, 5, weights.dspark.mk_rnn_b.gpu_addr);
                mm_argtable_set_addr(at, 6, dt_s);
                mm_argtable_set_addr(at, 7, dsp_latent.gpu_addr);
                mm_argtable_set_addr(at, 8, pr);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx);

                InkMarkovLogitsParams lp{VOCAB, step, n_groups, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                if (use_q4_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr);
                    mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 8, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                } else if (use_q8_markov) {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr);
                    mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 8, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_dsp_mk_logits);
                    mm_argtable_set_addr(at, 0, bl_s);
                    mm_argtable_set_addr(at, 1, weights.dspark.fold_w_t.gpu_addr);
                    mm_argtable_set_addr(at, 2, weights.dspark.fold_b.gpu_addr);
                    mm_argtable_set_addr(at, 3, dsp_latent.gpu_addr);
                    mm_argtable_set_addr(at, 4, dsp_grp_val.gpu_addr);
                    mm_argtable_set_addr(at, 5, dsp_grp_idx.gpu_addr);
                    mm_argtable_set_addr(at, 6, dsp_grp_sum.gpu_addr);
                    mm_argtable_set_addr(at, 7, pl);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, n_groups, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_dsp_mk_reduce);
                mm_argtable_set_addr(at, 0, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 1, dsp_grp_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 3, dt_s);
                mm_argtable_set_addr(at, 4, dc_s);
                mm_argtable_set_addr(at, 5, pl);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);
        const uint32_t* dt = (const uint32_t*)dsp_draft_toks.cpu_ptr;
        const float* dc = (const float*)dsp_draft_conf.cpu_ptr;
        uint32_t n_out = do_tree ? tree_br : n_active;
        for (uint32_t s = 0; s < n_out; ++s) {
            for (uint32_t i = 0; i < n_drafts; ++i) {
                out_drafts[s][i] = dt[s * 8u + i + 1u];
                out_confs[s][i]  = dc[s * 8u + i];
            }
        }
        double prop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats.dspark_prop_ms += prop_ms;
        return prop_ms;
    }

    double dspark_propose(uint32_t slot, uint32_t anchor_tok, uint32_t anchor_pos, uint32_t n_drafts,
                          uint32_t* out_drafts, float* out_confs = nullptr) {
        uint32_t tmp_d[MAX_SLOTS][8] = {};
        float tmp_c[MAX_SLOTS][8] = {};
        double ms = dspark_propose_batch(&slot, &anchor_tok, &anchor_pos, 1u, n_drafts, tmp_d, tmp_c);
        for (uint32_t i = 0; i < n_drafts; ++i) {
            out_drafts[i] = tmp_d[0][i];
            if (out_confs) out_confs[i] = tmp_c[0][i];
        }
        t_prop_ema = 0.85f * t_prop_ema + 0.15f * (float)ms;
        return ms;
    }

    // Move 37 R3: Single-pass 4-wide max + fused multi-candidate exact Leviathan-Chen T>0 verifier!
    // Eliminates double 200K CPU scans on every rejection AND supports 1..4 distinct draft branches losslessly!
    // Returns index in [0..n_cands-1] if candidate `cands[idx]` was accepted, or -1 if rejected (putting residual sample in *out_tok).
    uint32_t pick_gpu_topk(float temperature, int top_k, uint32_t lm_rows = 1u) const {
        if (gpu_topk_mode == GPU_TOPK_OFF || temperature <= 0.0f) return 0u;
        if (gpu_topk_mode == GPU_TOPK_ALL) {
            return (top_k > 0 && top_k <= (int)TOPK_MAX_K) ? (uint32_t)top_k : 32u;
        }
        if (lm_rows <= 8u) {
            // Hybrid c1 T>0: lazy 16-wide ARM64 NEON scans only accepted rows when top_k==0; explicit top_k<=32 uses GPU Top-K!
            return (top_k > 0 && top_k <= 32) ? (uint32_t)top_k : 0u;
        }
        // c4/c8 & B=9..12 batched verify: GPU Batched Top-K eliminates 9..32 CPU 200K vocab scans!
        return (top_k > 0 && top_k <= (int)TOPK_MAX_K) ? (uint32_t)top_k : 32u;
    }

    void extract_candidates_hybrid(uint32_t row_idx, float temperature, int top_k,
                                   float& out_mx, std::vector<std::pair<float, uint32_t>>& cand) const {
        float mx = -1e30f;
        const bool have_gpu_tk = (last_gpu_topk_k > 0u && row_idx < last_gpu_topk_rows);
        const float* tk_v = have_gpu_tk
            ? (const float*)((const uint8_t*)moe_mid.cpu_ptr + TOPK_OV_OFF) + (size_t)row_idx * last_gpu_topk_k
            : nullptr;
        const uint32_t* tk_i = have_gpu_tk
            ? (const uint32_t*)((const uint8_t*)moe_mid.cpu_ptr + TOPK_OI_OFF) + (size_t)row_idx * last_gpu_topk_k
            : nullptr;

        if (have_gpu_tk) {
            mx = tk_v[0];
            float thresh = mx - 18.0f * temperature;
            if ((top_k > 0 && top_k <= (int)last_gpu_topk_k) ||
                (top_k == 0 && tk_v[last_gpu_topk_k - 1u] < thresh)) {
                uint32_t lim = (top_k > 0) ? (uint32_t)top_k : last_gpu_topk_k;
                cand.reserve(lim);
                for (uint32_t k = 0u; k < lim; ++k) {
                    if (tk_v[k] < thresh && k > 0u) break;
                    if (tk_i[k] < VOCAB) cand.push_back({tk_v[k], tk_i[k]});
                }
                out_mx = mx;
                return;
            }
        }
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        if (!have_gpu_tk) {
            float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
            float32x4_t vm2 = vdupq_n_f32(-1e30f), vm3 = vdupq_n_f32(-1e30f);
            uint32_t i = 0u;
            for (; i + 16u <= VOCAB; i += 16u) {
                vm0 = vmaxq_f32(vm0, vld1q_f32(lg + i));
                vm1 = vmaxq_f32(vm1, vld1q_f32(lg + i + 4u));
                vm2 = vmaxq_f32(vm2, vld1q_f32(lg + i + 8u));
                vm3 = vmaxq_f32(vm3, vld1q_f32(lg + i + 12u));
            }
            mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
            for (; i < VOCAB; ++i) if (lg[i] > mx) mx = lg[i];
        }
        cand.reserve(128);
        float thresh = mx - 18.0f * temperature;
        float32x4_t vth = vdupq_n_f32(thresh);
        uint32_t v = 0u;
        for (; v + 16u <= VOCAB; v += 16u) {
            uint32x4_t m0 = vcgeq_f32(vld1q_f32(lg + v), vth);
            uint32x4_t m1 = vcgeq_f32(vld1q_f32(lg + v + 4u), vth);
            uint32x4_t m2 = vcgeq_f32(vld1q_f32(lg + v + 8u), vth);
            uint32x4_t m3 = vcgeq_f32(vld1q_f32(lg + v + 12u), vth);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if (vmaxvq_u32(any)) {
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (lg[v + j] >= thresh) cand.push_back({lg[v + j], v + j});
                }
            }
        }
        for (; v < VOCAB; ++v) if (lg[v] >= thresh) cand.push_back({lg[v], v});
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) {
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        out_mx = mx;
    }

    int verify_sample_t(uint32_t row_idx, const uint32_t* cands, uint32_t n_cands,
                        float temperature, float top_p, int top_k, uint32_t* out_tok) {
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        std::vector<std::pair<float, uint32_t>> cand;
        extract_candidates_hybrid(row_idx, temperature, top_k, mx, cand);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t k = 0; k < cand.size(); ++k) {
            probs[k] = std::exp((double)(cand[k].first - mx) * inv_t);
            sum += probs[k];
        }
        double inv_s = 1.0 / sum;
        for (size_t k = 0; k < cand.size(); ++k) probs[k] *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t k = 0; k < cand.size(); ++k) {
                cum += probs[k];
                if (cum >= top_p) { cut = k + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
            double s2 = 0.0;
            for (double p : probs) s2 += p;
            for (double& p : probs) p /= s2;
        }

        // Exact sequential Leviathan-Chen over n_cands distinct draft candidates (100% lossless!)
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double rem_mass = 1.0;
        for (uint32_t c = 0u; c < n_cands; ++c) {
            uint32_t dtok = cands[c];
            size_t match_idx = cand.size();
            for (size_t k = 0; k < cand.size(); ++k) {
                if (cand[k].second == dtok) { match_idx = k; break; }
            }
            double pd = (match_idx < cand.size()) ? probs[match_idx] : 0.0;
            double acc_p = (rem_mass > 1e-12) ? std::min(1.0, pd / rem_mass) : 0.0;
            if (uni(rng) < acc_p) {
                *out_tok = dtok;
                return (int)c;
            }
            if (match_idx < cand.size()) {
                rem_mass -= probs[match_idx];
                probs[match_idx] = 0.0;
            }
        }

        // Sample exact residual distribution p(x) / rem_mass excluding all tested candidates!
        if (rem_mass <= 1e-12) {
            *out_tok = (n_cands > 0u) ? cands[0] : cand[0].second;
            return -1;
        }
        double r = uni(rng) * rem_mass, cum = 0.0;
        for (size_t k = 0; k < cand.size(); ++k) {
            if (probs[k] <= 0.0) continue;
            cum += probs[k];
            if (r <= cum) { *out_tok = cand[k].second; return -1; }
        }
        for (size_t k = cand.size(); k-- > 0;) {
            if (probs[k] > 0.0) { *out_tok = cand[k].second; return -1; }
        }
        *out_tok = cand[0].second;
        return -1;
    }

    // 100% Lossless Exact Nucleus Keyed Gumbel-Max Sampler!
    // By the Gumbel-Max Theorem: argmax_{v in nucleus} ((logit_v - mx)/T + G_v) has the EXACT top-k/top-p categorical distribution!
    // Sharing G_v = gumbel_noise(gumbel_pos_key(seed, pos), v) with DFlash2 couples draft & target for high T>0 acceptance with zero bias.
    uint32_t sample_row_gumbel(uint32_t row_idx, uint32_t pos, float temperature, float top_p, int top_k, uint64_t seed) const {
        if (temperature <= 0.0f) {
            return ((const uint32_t*)argmax_buf.cpu_ptr)[row_idx];
        }
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        std::vector<std::pair<float, uint32_t>> cand;
        extract_candidates_hybrid(row_idx, temperature, top_k, mx, cand);
        if (top_p > 0.0f && top_p < 1.0f && cand.size() > 1u) {
            double sum = 0.0;
            std::vector<double> probs(cand.size());
            for (size_t k = 0; k < cand.size(); ++k) {
                probs[k] = std::exp((double)(cand[k].first - mx) * inv_t);
                sum += probs[k];
            }
            double inv_s = 1.0 / sum;
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t k = 0; k < cand.size(); ++k) {
                cum += probs[k] * inv_s;
                if (cum >= top_p) { cut = k + 1u; break; }
            }
            cand.resize(cut);
        }
        if (cand.size() == 1u) return cand[0].second;
        uint64_t pkey = gumbel_pos_key(seed, pos);
        uint32_t best_tok = cand[0].second;
        float best_sc = -1e30f;
        for (const auto& kv : cand) {
            float sc = (kv.first - mx) * inv_t + gumbel_noise(pkey, kv.second);
            if (sc > best_sc) { best_sc = sc; best_tok = kv.second; }
        }
        return best_tok;
    }

    uint32_t sample_row(uint32_t row_idx, float temperature, float top_p, int top_k,
                        float* out_prob_of_tok = nullptr, uint32_t query_tok = 0) {
        if (temperature <= 0.0f) {
            uint32_t tok = ((const uint32_t*)argmax_buf.cpu_ptr)[row_idx];
            if (out_prob_of_tok) *out_prob_of_tok = (tok == query_tok) ? 1.0f : 0.0f;
            return tok;
        }
        if (!out_prob_of_tok) {
            uint32_t tok = 0u;
            verify_sample_t(row_idx, nullptr, 0u, temperature, top_p, top_k, &tok);
            return tok;
        }
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        for (uint32_t i = 0; i < VOCAB; ++i) mx = std::max(mx, lg[i]);
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(256);
        float thresh = mx - 18.0f * temperature;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            if (lg[i] >= thresh) cand.push_back({lg[i], i});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - mx) * inv_t);
            sum += probs[i];
        }
        double inv_s = 1.0 / sum;
        for (size_t i = 0; i < cand.size(); ++i) probs[i] *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += probs[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
            double s2 = 0.0;
            for (double p : probs) s2 += p;
            for (double& p : probs) p /= s2;
        }
        if (out_prob_of_tok) {
            float pq = 0.0f;
            for (size_t i = 0; i < cand.size(); ++i) {
                if (cand[i].second == query_tok) { pq = (float)probs[i]; break; }
            }
            *out_prob_of_tok = pq;
        }
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double r = uni(rng), cum = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i];
            if (r <= cum) return cand[i].second;
        }
        return cand.back().second;
    }

    uint32_t sample_row_excluding(uint32_t row_idx, uint32_t exclude_tok, float temperature, float top_p, int top_k) {
        const float* lg = (const float*)logits_buf.cpu_ptr + (size_t)row_idx * VOCAB;
        float inv_t = 1.0f / temperature;
        float mx = -1e30f;
        for (uint32_t i = 0; i < VOCAB; ++i) mx = std::max(mx, lg[i]);
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(256);
        float thresh = mx - 18.0f * temperature;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            if (lg[i] >= thresh) cand.push_back({lg[i], i});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        if (top_k > 0 && (int)cand.size() > top_k) cand.resize((size_t)top_k);
        double sum = 0.0;
        std::vector<double> probs(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp((double)(cand[i].first - mx) * inv_t);
            sum += probs[i];
        }
        for (double& p : probs) p /= sum;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = cand.size();
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += probs[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
            cand.resize(cut);
            probs.resize(cut);
        }
        double rem = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            if (cand[i].second == exclude_tok) probs[i] = 0.0;
            rem += probs[i];
        }
        if (rem <= 1e-12) return exclude_tok;
        std::uniform_real_distribution<double> uni(0.0, rem);
        double r = uni(rng), cum = 0.0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i];
            if (probs[i] > 0.0 && r <= cum) return cand[i].second;
        }
        return cand.back().second;
    }

    uint32_t prefill(uint32_t slot, const uint32_t* tokens, uint32_t n_tokens,
                     float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                     bool observe_dspark = true, LayerDiag* out_diag = nullptr,
                     uint32_t ckpt_local = 0u, const std::atomic<bool>* cancel_flag = nullptr) {
        if (n_tokens == 0u) return 0u;
        flush_pending_observe();
        uint32_t start = slot_pos[slot];
        uint32_t obs_win = weights.dflash2.loaded ? (uint32_t)df2_prefill_win : SWA_WIN;
        uint32_t dsp_start_idx = (n_tokens > obs_win) ? (n_tokens - obs_win) : 0u;

        bool skip_unembed = (top_k == -2);
        std::vector<uint32_t> pos_v(MAX_M), sl_v(MAX_M, slot);
        // Move 37 R9: Balanced multi-chunk prefill with Greedy Unbalanced Tail Rule!
        // When n_tokens % MAX_M <= 256 (e.g. 4130 = 4096 + 34), keep 4096 on nax128_bk128 + fast 3-bucket tail (~38 ms) instead of 2x 2065!
        uint32_t n_chunks = (n_tokens + MAX_M - 1u) / MAX_M;
        uint32_t chunk_lim = (n_tokens + n_chunks - 1u) / n_chunks;
        if (n_tokens > MAX_M && (n_tokens % MAX_M) > 0u && (n_tokens % MAX_M) <= 256u) {
            chunk_lim = MAX_M;
        }
        for (uint32_t off = 0; off < n_tokens; off += chunk_lim) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return 0u;
            uint32_t cnt = std::min(chunk_lim, n_tokens - off);
            uint32_t c_start = start + off;
            for (uint32_t i = 0; i < cnt; ++i) pos_v[i] = c_start + i;
            bool is_last = (off + cnt == n_tokens);
            bool need_cap = observe_dspark && has_drafter() && (off + cnt > dsp_start_idx);
            uint32_t chunk_ckpt = (ckpt_local > off && ckpt_local <= off + cnt) ? (ckpt_local - off) : 0u;
            uint32_t gtk = (is_last && !skip_unembed) ? pick_gpu_topk(temperature, top_k, 1u) : 0u;
            forward_batch(tokens + off, pos_v.data(), sl_v.data(), cnt, 1u, cnt, slot,
                          cnt >= 16u, c_start, false, need_cap, (is_last && !skip_unembed) ? 1u : 0u,
                          is_last ? out_diag : nullptr, nullptr, nullptr, gtk, false, chunk_ckpt);
            if (is_last) {
                std::memcpy(last_prefill_h, (const uint16_t*)norm_q.cpu_ptr + (size_t)(cnt - 1u) * H, (size_t)H * 2ull);
            }
            slot_pos[slot] = c_start + cnt;
            if (need_cap) {
                uint32_t obs_local = (off < dsp_start_idx) ? (dsp_start_idx - off) : 0u;
                if (is_last && !skip_unembed) {
                    // Defer last-chunk DSpark observe into first propose CB: emits first token immediately!
                    pending_obs_list[slot] = {true, slot, c_start + obs_local, cnt, obs_local, cnt - obs_local};
                } else {
                    dspark_observe(slot, c_start + obs_local, cnt, obs_local, cnt - obs_local);
                }
            }
        }
        hist_append(slot, tokens, n_tokens);
        slot_prompt_len[slot] = (uint32_t)slot_hist[slot].size();
        if (skip_unembed) return 0u;
        uint32_t first = (weights.dflash2.loaded && temperature > 0.0f)
            ? sample_row_gumbel(0, start + n_tokens - 1u, temperature, top_p, top_k, slot_seed[slot])
            : sample_row(0, temperature, top_p, top_k);
        hist_append(slot, &first, 1u);
        return first;
    }

    // Inkling-2 Multimodal Prefill: standard 1D causal attention + post-embed_norm BF16 vision scatter.
    // Compatible with DFlash2 / DSpark speculative decoding (drafter observes post-scatter target taps [5,23,41,48]!).
    uint32_t prefill_embeds(uint32_t slot, const uint32_t* tokens, uint32_t n_tokens,
                            const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
                            float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                            bool observe_dspark = true, LayerDiag* out_diag = nullptr,
                            const std::atomic<bool>* cancel_flag = nullptr) {
        if (n_tokens == 0u) return 0u;
        if (num_mm_tokens == 0u || !mm_positions || !mm_embeds_bf16) {
            return prefill(slot, tokens, n_tokens, temperature, top_p, top_k, observe_dspark, out_diag, 0u, cancel_flag);
        }
        flush_pending_observe();
        uint32_t start = slot_pos[slot];
        uint32_t obs_win = weights.dflash2.loaded ? (uint32_t)df2_prefill_win : SWA_WIN;
        uint32_t dsp_start_idx = (n_tokens > obs_win) ? (n_tokens - obs_win) : 0u;

        bool skip_unembed = (top_k == -2);
        std::vector<uint32_t> pos_v(MAX_M), sl_v(MAX_M, slot);
        std::vector<uint32_t> chunk_mm_pos;
        std::vector<uint16_t> chunk_mm_emb;
        chunk_mm_pos.reserve(std::min<uint32_t>(num_mm_tokens, MAX_M));

        uint32_t n_chunks = (n_tokens + MAX_M - 1u) / MAX_M;
        uint32_t chunk_lim = (n_tokens + n_chunks - 1u) / n_chunks;
        if (n_tokens > MAX_M && (n_tokens % MAX_M) > 0u && (n_tokens % MAX_M) <= 256u) {
            chunk_lim = MAX_M;
        }
        for (uint32_t off = 0u; off < n_tokens; off += chunk_lim) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) return 0u;
            uint32_t cnt = std::min(chunk_lim, n_tokens - off);
            uint32_t c_start = start + off;
            for (uint32_t i = 0u; i < cnt; ++i) pos_v[i] = c_start + i;
            bool is_last = (off + cnt == n_tokens);
            bool need_cap = observe_dspark && has_drafter() && (off + cnt > dsp_start_idx);
            uint32_t gtk = (is_last && !skip_unembed) ? pick_gpu_topk(temperature, top_k, 1u) : 0u;

            chunk_mm_pos.clear();
            chunk_mm_emb.clear();
            const int32_t lo_i = (int32_t)off;
            const int32_t hi_i = (int32_t)(off + cnt);
            for (uint32_t mi = 0u; mi < num_mm_tokens; ++mi) {
                int32_t p = mm_positions[mi];
                if (p >= lo_i && p < hi_i) {
                    chunk_mm_pos.push_back((uint32_t)(p - lo_i));
                    const uint16_t* row = mm_embeds_bf16 + (size_t)mi * H;
                    chunk_mm_emb.insert(chunk_mm_emb.end(), row, row + H);
                }
            }

            forward_batch(tokens + off, pos_v.data(), sl_v.data(), cnt, 1u, cnt, slot,
                          cnt >= 16u, c_start, false, need_cap, (is_last && !skip_unembed) ? 1u : 0u,
                          is_last ? out_diag : nullptr, nullptr, nullptr, gtk, false, 0u,
                          chunk_mm_pos.empty() ? nullptr : chunk_mm_pos.data(),
                          chunk_mm_emb.empty() ? nullptr : chunk_mm_emb.data(),
                          (uint32_t)chunk_mm_pos.size());
            if (is_last) {
                std::memcpy(last_prefill_h, (const uint16_t*)norm_q.cpu_ptr + (size_t)(cnt - 1u) * H, (size_t)H * 2ull);
            }
            slot_pos[slot] = c_start + cnt;
            if (need_cap) {
                uint32_t obs_local = (off < dsp_start_idx) ? (dsp_start_idx - off) : 0u;
                if (is_last && !skip_unembed) {
                    pending_obs_list[slot] = {true, slot, c_start + obs_local, cnt, obs_local, cnt - obs_local};
                } else {
                    dspark_observe(slot, c_start + obs_local, cnt, obs_local, cnt - obs_local);
                }
            }
        }
        // Append only non-image text tokens to PLD history so repeated image placeholders never pollute n-gram lookup
        {
            static constexpr uint32_t TOK_IMG_PLACEHOLDER = 200054u;
            std::vector<uint32_t> text_hist;
            text_hist.reserve(std::min<uint32_t>(n_tokens, 16384u));
            uint32_t hstart = (n_tokens > 32768u) ? (n_tokens - 32768u) : 0u;
            for (uint32_t i = hstart; i < n_tokens; ++i) {
                if (tokens[i] != TOK_IMG_PLACEHOLDER) text_hist.push_back(tokens[i]);
            }
            if (!text_hist.empty()) hist_append(slot, text_hist.data(), (uint32_t)text_hist.size());
            slot_prompt_len[slot] = (uint32_t)slot_hist[slot].size();
        }
        if (skip_unembed) return 0u;
        uint32_t first = (weights.dflash2.loaded && temperature > 0.0f)
            ? sample_row_gumbel(0, start + n_tokens - 1u, temperature, top_p, top_k, slot_seed[slot])
            : sample_row(0, temperature, top_p, top_k);
        hist_append(slot, &first, 1u);
        return first;
    }

    // Move 37 R5: Multi-Slot Batched Prefill (reads 17.87 GiB weights ONCE for all n_req concurrent prompts!)
    // Requires n_req in [2..n_slots] and sum(lens) <= MAX_M (4096). 100% lossless exact parity with single prefill!
    void prefill_batch(const uint32_t* slots_in, const uint32_t* const* tok_ptrs, const uint32_t* lens,
                       uint32_t n_req, const float* temps, const float* top_ps, const int* top_ks,
                       bool observe_dspark, uint32_t* out_first_toks) {
        if (n_req == 0u) return;
        if (n_req == 1u) {
            out_first_toks[0] = prefill(slots_in[0], tok_ptrs[0], lens[0], temps[0], top_ps[0], top_ks[0], observe_dspark, nullptr);
            return;
        }
        flush_pending_observe();
        VarSlotLayout vlay{};
        vlay.enabled = true;
        uint32_t M_tot = 0u;
        for (uint32_t r = 0u; r < n_req; ++r) M_tot += lens[r];
        std::vector<uint32_t> tok_v(M_tot), pos_v(M_tot), sl_v(M_tot);
        uint32_t cur = 0u;
        uint32_t gtk = 0u;
        for (uint32_t r = 0u; r < n_req; ++r) {
            uint32_t sid = slots_in[r];
            uint32_t len = lens[r];
            uint32_t sp  = slot_pos[sid];
            vlay.off[r]       = cur;
            vlay.cnt[r]       = len;
            vlay.id[r]        = sid;
            vlay.start_pos[r] = sp;
            for (uint32_t i = 0u; i < len; ++i) {
                tok_v[cur + i] = tok_ptrs[r][i];
                pos_v[cur + i] = sp + i;
                sl_v[cur + i]  = sid;
            }
            cur += len;
            gtk = std::max(gtk, pick_gpu_topk(temps[r], top_ks[r], n_req));
        }
        bool need_cap = observe_dspark && has_drafter();
        forward_batch(tok_v.data(), pos_v.data(), sl_v.data(), M_tot, n_req, 0u, 0u,
                      true /*is_prefill*/, 0u, false /*save_xp*/, need_cap, 3u /*gather last row/slot*/,
                      nullptr, &vlay, nullptr, gtk);
        uint32_t obs_win = weights.dflash2.loaded ? (uint32_t)df2_prefill_win : SWA_WIN;
        for (uint32_t r = 0u; r < n_req; ++r) {
            uint32_t sid = slots_in[r];
            uint32_t len = lens[r];
            uint32_t sp  = vlay.start_pos[r];
            slot_pos[sid] = sp + len;
            if (need_cap) {
                uint32_t obs_local = (len > obs_win) ? (len - obs_win) : 0u;
                pending_obs_list[sid] = {true, sid, sp + obs_local, M_tot, vlay.off[r] + obs_local, len - obs_local};
            }
            out_first_toks[r] = (weights.dflash2.loaded && temps[r] > 0.0f)
                ? sample_row_gumbel(r, sp + len - 1u, temps[r], top_ps[r], top_ks[r], slot_seed[sid])
                : sample_row(r, temps[r], top_ps[r], top_ks[r]);
            hist_append(sid, tok_ptrs[r], len);
            slot_prompt_len[sid] = (uint32_t)slot_hist[sid].size();
            hist_append(sid, &out_first_toks[r], 1u);
        }
    }

    uint32_t decode_step_ar(uint32_t slot, uint32_t tok, float temperature = 0.0f, float top_p = 1.0f, int top_k = 0,
                            bool observe_dspark = false, LayerDiag* out_diag = nullptr) {
        flush_pending_observe();
        uint32_t p = slot_pos[slot];
        uint32_t gtk = pick_gpu_topk(temperature, top_k, 1u);
        forward_batch(&tok, &p, &slot, 1u, 1u, 1u, slot, false, p, false,
                      observe_dspark && has_drafter(), 1u, out_diag, nullptr, nullptr, gtk);
        slot_pos[slot] = p + 1u;
        if (observe_dspark && has_drafter()) {
            dspark_observe(slot, p, 1u, 0u, 1u);
        }
        stats.tokens_emitted++;
        uint32_t nt = (weights.dflash2.loaded && temperature > 0.0f)
            ? sample_row_gumbel(0, p, temperature, top_p, top_k, slot_seed[slot])
            : sample_row(0, temperature, top_p, top_k);
        hist_append(slot, &nt, 1u);
        return nt;
    }

    void decode_step_batch(const uint32_t* active_slots, const uint32_t* toks, uint32_t n_active,
                           const float* temps, const float* top_ps, const int* top_ks, uint32_t* out_toks) {
        flush_pending_observe();
        uint32_t pos[MAX_SLOTS];
        for (uint32_t i = 0; i < n_active; ++i) pos[i] = slot_pos[active_slots[i]];
        bool contig = true;
        for (uint32_t i = 0; i < n_active; ++i) if (active_slots[i] != i) contig = false;
        if (contig && n_active > 1u) {
            uint32_t gtk = 0u;
            for (uint32_t i = 0; i < n_active; ++i) gtk = std::max(gtk, pick_gpu_topk(temps[i], top_ks[i], n_active));
            forward_batch(toks, pos, active_slots, n_active, n_active, 1u, 0u, false, 0u, false, false, 2u,
                          nullptr, nullptr, nullptr, gtk);
            for (uint32_t i = 0; i < n_active; ++i) {
                slot_pos[i] = pos[i] + 1u;
                out_toks[i] = sample_row(i, temps[i], top_ps[i], top_ks[i]);
                hist_append(i, &out_toks[i], 1u);
                stats.tokens_emitted++;
            }
        } else {
            for (uint32_t i = 0; i < n_active; ++i) {
                out_toks[i] = decode_step_ar(active_slots[i], toks[i], temps[i], top_ps[i], top_ks[i], false);
            }
        }
    }

    // General-Parent Calibrated DFlash2 Speculative Tree Verify (Exact T=0 Greedy + Exact Keyed Gumbel-Max T>0!)
    // Branches at ANY depth 0..6 where conditional probability splits, maximizing E[tokens] / (T_verify(B) + T_prop)!
    std::vector<uint32_t> decode_step_dflash2_tree(uint32_t slot, uint32_t anchor_tok,
                                                   float temperature = 0.0f, float top_p = 1.0f, int top_k = 0) {
        uint32_t max_k = (uint32_t)std::clamp(draft_k, 1, 7);
        uint32_t p0 = slot_pos[slot];
        double prop_ms = dflash2_run_gpu(&slot, &anchor_tok, &p0, 1u, max_k);
        t_prop_ema = 0.85f * t_prop_ema + 0.15f * (float)prop_ms;

        const uint32_t* ui    = (const uint32_t*)df2_ui.cpu_ptr;
        const float* probs    = (const float*)df2_edge_probs.cpu_ptr;
        const float* e_logits = (const float*)df2_edge_logits.cpu_ptr;
        auto p_at = [&](uint32_t e, uint32_t prev_c, uint32_t c) -> float {
            return probs[((size_t)e * 16u + prev_c) * 16u + c];
        };
        auto z_at = [&](uint32_t e, uint32_t prev_c, uint32_t c) -> float {
            return e_logits[((size_t)e * 16u + prev_c) * 16u + c];
        };

        const uint64_t seed = slot_seed[slot];
        const bool stoch = (temperature > 0.0f);
        const float inv_t = stoch ? (1.0f / temperature) : 0.0f;
        const bool allow_branch = (max_tree_br != 1);
        const uint32_t eff_max_b = (stoch && !max_tree_b_overridden) ? std::max<uint32_t>(12u, (uint32_t)max_tree_b) : (uint32_t)max_tree_b;
        const uint32_t max_b = use_bayes_pruner
            ? (allow_branch ? std::clamp(eff_max_b, 8u, 16u) : (max_k + 1u))
            : (max_k + 1u);

        // Precompute per-node coupled/raw child probability distributions on demand
        int      parent[16];
        uint32_t depth[16];
        uint32_t node_tok[16];
        uint32_t node_cand[16];
        float    node_raw_p[16];
        float    reach_p[16];
        float    child_prob[16][16];
        bool     child_used[16][16];
        float    child_cal_sum[16];
        uint32_t n_children[16];

        auto init_node_dist = [&](uint32_t u) {
            for (uint32_t c = 0; c < 16u; ++c) { child_prob[u][c] = 0.0f; child_used[u][c] = false; }
            child_cal_sum[u] = 0.0f;
            n_children[u] = 0u;
            uint32_t d = depth[u];
            if (d >= max_k) return;
            uint32_t prev_c = (u == 0u) ? 0u : node_cand[u];
            if (!stoch) {
                for (uint32_t c = 0; c < 16u; ++c) {
                    if (ui[d * 16u + c] < VOCAB) child_prob[u][c] = std::max(p_at(d, prev_c, c), 0.0f);
                }
            } else {
                uint64_t pkey = gumbel_pos_key(seed, p0 + d);
                float sc[16];
                float mx = -1e30f;
                for (uint32_t c = 0; c < 16u; ++c) {
                    uint32_t tok = ui[d * 16u + c];
                    if (tok < VOCAB) {
                        float g = gumbel_noise(pkey, tok);
                        sc[c] = (z_at(d, prev_c, c) * inv_t + df2_gumbel_alpha * g) * df2_gumbel_beta;
                        if (sc[c] > mx) mx = sc[c];
                    } else {
                        sc[c] = -1e30f;
                    }
                }
                float sum = 0.0f;
                for (uint32_t c = 0; c < 16u; ++c) {
                    if (sc[c] > -1e20f) {
                        child_prob[u][c] = std::exp(sc[c] - mx);
                        sum += child_prob[u][c];
                    }
                }
                if (sum > 0.0f) {
                    float inv_s = 1.0f / sum;
                    for (uint32_t c = 0; c < 16u; ++c) child_prob[u][c] *= inv_s;
                }
            }
        };

        parent[0] = -1;
        depth[0] = 0u;
        node_tok[0] = anchor_tok;
        node_cand[0] = 0u;
        node_raw_p[0] = 1.0f;
        reach_p[0] = 1.0f;
        init_node_dist(0u);

        uint32_t built_B = 1u;
        uint32_t best_B  = 1u;
        float cur_emit   = 1.0f;
        float best_rate  = 1.0f / (t_verify_ema[1] + t_prop_ema);

        for (uint32_t nb = 2u; nb <= max_b; ++nb) {
            int best_u = -1;
            int best_c = -1;
            float best_gain = 0.0f;
            float best_raw  = 0.0f;

            for (uint32_t u = 0u; u < built_B; ++u) {
                if (depth[u] >= max_k) continue;
                if (!allow_branch && n_children[u] >= 1u) continue;
                uint32_t d = depth[u];
                float rem_cap = std::max(0.0f, 0.99f - child_cal_sum[u]);
                if (rem_cap <= 1e-4f) continue;
                for (uint32_t c = 0; c < 16u; ++c) {
                    if (child_used[u][c]) continue;
                    uint32_t tok = ui[d * 16u + c];
                    if (tok >= VOCAB) continue;
                    float rp = child_prob[u][c];
                    if (rp <= 1e-4f) continue;
                    // Skip duplicate token among existing children of u
                    bool dup = false;
                    for (uint32_t v = u + 1u; v < built_B; ++v) {
                        if (parent[v] == (int)u && node_tok[v] == tok) { dup = true; break; }
                    }
                    if (dup) continue;
                    float cal_p = std::min(df2_calib[slot].prob(rp), rem_cap);
                    float gain = reach_p[u] * cal_p;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_u = (int)u;
                        best_c = (int)c;
                        best_raw = rp;
                    }
                }
            }
            if (best_u < 0 || best_gain < 0.015f) break;

            uint32_t idx = built_B++;
            parent[idx]     = best_u;
            depth[idx]      = depth[best_u] + 1u;
            node_tok[idx]   = ui[depth[best_u] * 16u + (uint32_t)best_c];
            node_cand[idx]  = (uint32_t)best_c;
            node_raw_p[idx] = best_raw;
            reach_p[idx]    = best_gain;
            child_used[best_u][best_c] = true;
            child_cal_sum[best_u] += std::min(df2_calib[slot].prob(best_raw), std::max(0.0f, 0.99f - child_cal_sum[best_u]));
            n_children[best_u]++;
            init_node_dist(idx);

            cur_emit += best_gain;
            if (!use_bayes_pruner) {
                best_B = built_B;
            } else {
                uint32_t n_splits = 0u;
                for (uint32_t u = 0u; u < built_B; ++u) if (n_children[u] > 1u) n_splits += (n_children[u] - 1u);
                float extra_ms = (n_splits > 0u) ? (0.35f * (float)n_splits) : 0.0f;
                float rate = cur_emit / (t_verify_ema[built_B] + t_prop_ema + extra_ms);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_B = built_B;
                }
            }
        }

        uint32_t B = best_B;
        bool is_branching = false;
        uint32_t toks[16], pos[16], sl[16];
        for (uint32_t i = 0u; i < B; ++i) {
            toks[i] = node_tok[i];
            pos[i]  = p0 + depth[i];
            sl[i]   = slot;
            if (i > 0u && parent[i] != (int)(i - 1u)) is_branching = true;
        }

        TreeVerifyLayout tlay{};
        if (is_branching) {
            tlay.enabled = true;
            tlay.base_pos = p0;
            tlay.build_from_parents(B, parent, depth);
        }

        uint32_t gtk = pick_gpu_topk(temperature, top_k, B);
        double ver_ms = forward_batch(toks, pos, sl, B, 1u, B, slot, false, p0, (B > 1u), true, (B > 1u) ? 2u : 1u,
                                      nullptr, nullptr, tlay.enabled ? &tlay : nullptr, gtk);
        if (B >= 1u && B <= 16u && ver_ms > 1.0 && ver_ms < 200.0) {
            if (!t_verify_scaled) {
                float scale = std::clamp((float)ver_ms / t_verify_ema[B], 0.25f, 2.5f);
                if (std::fabs(scale - 1.0f) > 0.18f) {
                    for (uint32_t bi = 1u; bi <= 16u; ++bi) t_verify_ema[bi] *= scale;
                } else {
                    if ((float)ver_ms < 2.0f * t_verify_ema[B]) t_verify_ema[B] = 0.85f * t_verify_ema[B] + 0.15f * (float)ver_ms;
                }
                t_verify_scaled = true;
            } else {
                if ((float)ver_ms < 2.0f * t_verify_ema[B]) t_verify_ema[B] = 0.85f * t_verify_ema[B] + 0.15f * (float)ver_ms;
            }
        }

        // Exact Tree Walk Verification (T=0 GPU argmax; T>0 exact keyed Gumbel-Max nucleus!)
        const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
        std::vector<uint32_t> emitted;
        emitted.reserve(8);
        uint32_t kept_rows[8];
        uint32_t n_kept = 1u;
        kept_rows[0] = 0u;
        uint32_t cur_u = 0u;
        uint32_t accepted = 0u;

        while (true) {
            uint32_t tok = stoch
                ? sample_row_gumbel(cur_u, p0 + depth[cur_u], temperature, top_p, top_k, seed)
                : am[cur_u];
            emitted.push_back(tok);

            int hit_v = -1;
            for (uint32_t v = cur_u + 1u; v < B; ++v) {
                if (parent[v] == (int)cur_u) {
                    bool hit = (node_tok[v] == tok);
                    df2_calib[slot].update(node_raw_p[v], hit);
                    if (hit && hit_v < 0) hit_v = (int)v;
                }
            }
            if (hit_v < 0) break;
            cur_u = (uint32_t)hit_v;
            kept_rows[n_kept++] = cur_u;
            accepted++;
        }

        slot_pos[slot] = p0 + n_kept;
        if (tlay.enabled) {
            commit_general_tree_state(slot, p0, B, kept_rows, n_kept);
        } else if (B > 1u && accepted < B - 1u) {
            slot_pos[slot] = p0 + B;
            rollback_slot_conv(slot, accepted, B - 1u, false);
        }

        if (B > 1u) {
            slot_acc_ema[slot] = 0.65f * slot_acc_ema[slot] + 0.35f * ((float)accepted / (float)(B - 1u));
        }
        pending_obs_list[slot] = {true, slot, p0, B, 0u, n_kept};
        hist_append(slot, emitted.data(), (uint32_t)emitted.size());

        stats.draft_proposed += (B - 1u);
        stats.draft_accepted += accepted;
        stats.spec_cycles++;
        stats.tokens_emitted += emitted.size();
        return emitted;
    }

    std::vector<uint32_t> decode_step_dspark(uint32_t slot, uint32_t anchor_tok,
                                             float temperature = 0.0f, float top_p = 1.0f, int top_k = 0) {
        const uint32_t kv_lim = std::min(max_global_ctx, slot_kv_limit[slot]);
        if (!has_drafter() || draft_k <= 0 || slot_pos[slot] + 16u >= kv_lim) {
            return {decode_step_ar(slot, anchor_tok, temperature, top_p, top_k, false)};
        }
        // Move 37 R10: Edit-Boundary >=10-Gram Cooldown-Bypass Escalating K=15->31->63->127 PLD (greedy-only, 100% lossless exact verify!)
        if (use_ngram && temperature <= 0.0f) {
            uint32_t min_n = 8u;
            if (slot_ngram_cd[slot] > 0) {
                slot_ngram_cd[slot]--;
                min_n = 10u; // Strong >=10-gram match immediately bypasses post-edit cooldown!
            }
            uint32_t ng_drafts[128] = {};
            uint32_t match_n = 0u;
            bool from_prompt = false;
            uint32_t ng_k = try_ngram_lookup(slot, anchor_tok, 127u, ng_drafts, &match_n, min_n, &from_prompt);
            uint32_t ng_base_k = (uint32_t)std::clamp(draft_k, 1, 7);
            uint32_t eff_cap = from_prompt
                ? ((slot_ngram_streak[slot] >= 2) ? 127u : ((slot_ngram_streak[slot] >= 1) ? 63u : ((match_n >= 10u) ? 31u : 15u)))
                : ng_base_k;
            if (slot_pos[slot] + 1u < kv_lim) {
                eff_cap = std::min(eff_cap, kv_lim - slot_pos[slot] - 1u);
            } else {
                eff_cap = 0u;
            }
            if (ng_k > eff_cap) ng_k = eff_cap;
            if (ng_k >= 4u) {
                if (match_n >= 10u) slot_ngram_cd[slot] = 0;
                uint32_t p0 = slot_pos[slot];
                uint32_t B = ng_k + 1u;
                uint32_t toks[128], pos[128], sl[128];
                toks[0] = anchor_tok; pos[0] = p0; sl[0] = slot;
                for (uint32_t i = 0; i < ng_k; ++i) {
                    toks[1u + i] = ng_drafts[i];
                    pos[1u + i]  = p0 + 1u + i;
                    sl[1u + i]   = slot;
                }
                const bool big_pld = (B > MAX_VERIFY_B);
                if (big_pld) {
                    flush_pending_conv_rollbacks();
                    // Snapshot exact 48-visit 3-row conv states in ckpt_* before B=33..128 verify (0 extra RSS, <0.08 ms!)
                    for (uint32_t v = 0; v < N_VISITS; ++v) {
                        std::memcpy(ckpt_k[v].cpu_ptr,    (float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u);
                        std::memcpy(ckpt_v[v].cpu_ptr,    (float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, 3u * 1024u * 4u);
                        std::memcpy(ckpt_attn[v].cpu_ptr, (float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     3u * H * 4u);
                        std::memcpy(ckpt_mlp[v].cpu_ptr,  (float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     3u * H * 4u);
                    }
                }
                forward_batch(toks, pos, sl, B, 1u, B, slot, (B >= 64u) /*flash NAX attn!*/, p0, !big_pld /*save_xp*/, true, 2u,
                              nullptr, nullptr, nullptr, 0u, true /*inline_flush_obs*/);
                const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
                std::vector<uint32_t> emitted;
                emitted.reserve(128);
                uint32_t accepted = 0u;
                for (uint32_t i = 0; i < ng_k; ++i) {
                    if (am[i] == ng_drafts[i]) {
                        emitted.push_back(ng_drafts[i]);
                        accepted++;
                    } else {
                        emitted.push_back(am[i]);
                        break;
                    }
                }
                if (accepted == ng_k) emitted.push_back(am[ng_k]);
                if (!big_pld) {
                    slot_pos[slot] = p0 + B;
                    if (accepted < ng_k) rollback_slot_conv(slot, accepted, ng_k, false);
                    pending_obs_list[slot] = {true, slot, p0, B, 0u, accepted + 1u};
                } else if (accepted == ng_k) {
                    slot_pos[slot] = p0 + B;
                    pending_obs_list[slot] = {true, slot, p0, B, 0u, B};
                } else {
                    // Exact conv rollback + replay ONLY the (accepted+1) verified tokens (only on rare edit boundaries!)
                    for (uint32_t v = 0; v < N_VISITS; ++v) {
                        std::memcpy((float*)k_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, ckpt_k[v].cpu_ptr,    3u * 1024u * 4u);
                        std::memcpy((float*)v_conv_st[v].cpu_ptr    + (size_t)slot * 3u * 1024u, ckpt_v[v].cpu_ptr,    3u * 1024u * 4u);
                        std::memcpy((float*)attn_conv_st[v].cpu_ptr + (size_t)slot * 3u * H,     ckpt_attn[v].cpu_ptr, 3u * H * 4u);
                        std::memcpy((float*)mlp_conv_st[v].cpu_ptr  + (size_t)slot * 3u * H,     ckpt_mlp[v].cpu_ptr,  3u * H * 4u);
                    }
                    uint32_t n_keep = accepted + 1u;
                    forward_batch(toks, pos, sl, n_keep, 1u, n_keep, slot, (n_keep >= 64u), p0, false, true, 0u,
                                  nullptr, nullptr, nullptr, 0u, false);
                    slot_pos[slot] = p0 + n_keep;
                    pending_obs_list[slot] = {true, slot, p0, n_keep, 0u, n_keep};
                }
                hist_append(slot, emitted.data(), (uint32_t)emitted.size());
                ngram_hits++;
                ngram_accepted += accepted;
                if (accepted == ng_k) {
                    slot_ngram_streak[slot] = std::min(slot_ngram_streak[slot] + 1, 3);
                } else {
                    slot_ngram_streak[slot] = (accepted >= 16u) ? 2 : ((accepted >= 8u) ? 1 : 0);
                    if (accepted < 2u) slot_ngram_cd[slot] = 3;
                }
                stats.draft_proposed += ng_k;
                stats.draft_accepted += accepted;
                stats.spec_cycles++;
                stats.tokens_emitted += emitted.size();
                return emitted;
            } else {
                slot_ngram_streak[slot] = 0;
            }
        }
        if (weights.dflash2.loaded) {
            return decode_step_dflash2_tree(slot, anchor_tok, temperature, top_p, top_k);
        }
        uint32_t max_k = (uint32_t)std::clamp(draft_k, 1, 7);
        uint32_t p0 = slot_pos[slot];
        uint32_t want_br = (max_tree_br > 0) ? (uint32_t)max_tree_br : ((temperature > 0.0f) ? 2u : 1u);
        bool can_tree = (use_q4_markov || use_q8_markov);
        uint32_t tree_br = (use_bayes_pruner && can_tree && want_br >= 2u)
            ? std::clamp(want_br, 1u, 4u) : 1u;

        uint32_t br_drafts[MAX_SLOTS][8] = {};
        float    br_confs[MAX_SLOTS][8]  = {};
        double prop_ms = dspark_propose_batch(&slot, &anchor_tok, &p0, 1u, max_k, br_drafts, br_confs, tree_br);
        t_prop_ema = 0.85f * t_prop_ema + 0.15f * (float)prop_ms;

        // Move 37 R3: Exact Concavity Marginal-Cost Bayes-Optimal Multi-Branch Speculative Tree Pruner!
        uint32_t kb[4] = {0u, 0u, 0u, 0u};
        uint32_t B = 1u;
        if (!use_bayes_pruner) {
            kb[0] = max_k;
            B = max_k + 1u;
        } else {
            float cal = slot_cal[slot];
            float raw_sum0 = 0.0f;
            for (uint32_t b = 0u; b < tree_br; ++b) raw_sum0 += std::max(br_confs[b][0], 0.0f);
            float cal0 = std::min(cal, 0.98f / std::max(raw_sum0, 1e-4f));
            float gain[4][8] = {};
            for (uint32_t b = 0u; b < tree_br; ++b) {
                bool dup = false;
                for (uint32_t pb = 0u; pb < b; ++pb) if (br_drafts[b][0] == br_drafts[pb][0]) dup = true;
                if (dup) continue;
                float g = std::clamp(br_confs[b][0] * cal0, 0.0f, 0.98f);
                gain[b][0] = g;
                uint32_t b_lim = (b == 0u) ? max_k : std::min<uint32_t>(max_k, 4u);
                for (uint32_t j = 1u; j < b_lim; ++j) {
                    g *= std::clamp(br_confs[b][j] * cal, 0.02f, 0.99f);
                    gain[b][j] = g;
                }
            }
            uint32_t max_b = (uint32_t)std::clamp(max_tree_b, 8, 16);
            uint32_t cur_k[4] = {0u, 0u, 0u, 0u};
            float cur_emit = 1.0f;
            float best_rate = 1.0f / (t_verify_ema[1] + t_prop_ema);
            uint32_t best_k[4] = {0u, 0u, 0u, 0u};
            uint32_t best_B = 1u;
            for (uint32_t nb = 2u; nb <= max_b; ++nb) {
                int pick_b = -1;
                float pick_g = 0.0f;
                for (uint32_t b = 0u; b < tree_br; ++b) {
                    if (cur_k[b] < max_k && gain[b][cur_k[b]] > pick_g) {
                        pick_g = gain[b][cur_k[b]];
                        pick_b = (int)b;
                    }
                }
                if (pick_b < 0 || pick_g <= 1e-4f) break;
                cur_k[pick_b]++;
                cur_emit += pick_g;
                uint32_t cur_nbr = 0u;
                for (uint32_t b = 0u; b < tree_br; ++b) if (cur_k[b] > 0u) cur_nbr++;
                float extra_ms = (cur_nbr >= 2u) ? (tree_moe_penalty_ms * (float)(cur_nbr - 1u)) : 0.0f;
                float rate = cur_emit / (t_verify_ema[nb] + t_prop_ema + extra_ms);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_B = nb;
                    for (uint32_t b = 0u; b < 4u; ++b) best_k[b] = cur_k[b];
                }
            }
            for (uint32_t b = 0u; b < 4u; ++b) kb[b] = best_k[b];
            B = best_B;
        }

        uint32_t act_br_idx[4] = {}, act_br_k[4] = {}, act_br_off[4] = {};
        uint32_t n_br = 0u;
        uint32_t toks[16], pos[16], sl[16], d_depth[16];
        int d_parent[16];
        toks[0] = anchor_tok; pos[0] = p0; sl[0] = slot; d_parent[0] = -1; d_depth[0] = 0u;
        uint32_t cur_row = 1u;
        for (uint32_t b = 0u; b < tree_br; ++b) {
            if (kb[b] == 0u) continue;
            act_br_idx[n_br] = b;
            act_br_k[n_br]   = kb[b];
            act_br_off[n_br] = cur_row;
            for (uint32_t i = 0u; i < kb[b]; ++i) {
                toks[cur_row] = br_drafts[b][i];
                pos[cur_row]  = p0 + 1u + i;
                sl[cur_row]   = slot;
                d_parent[cur_row] = (i == 0u) ? 0 : (int)(cur_row - 1u);
                d_depth[cur_row]  = 1u + i;
                cur_row++;
            }
            n_br++;
        }
        B = cur_row;

        TreeVerifyLayout tlay{};
        if (n_br >= 2u) {
            tlay.enabled = true;
            tlay.base_pos = p0;
            tlay.build_from_parents(B, d_parent, d_depth);
        }

        uint32_t gtk = pick_gpu_topk(temperature, top_k, B);
        double ver_ms = forward_batch(toks, pos, sl, B, 1u, B, slot, false, p0, (B > 1u), true, (B > 1u) ? 2u : 1u,
                                      nullptr, nullptr, tlay.enabled ? &tlay : nullptr, gtk);
        if (B >= 1u && B <= 16u && ver_ms > 1.0 && ver_ms < 200.0) {
            if (!t_verify_scaled) {
                float scale = std::clamp((float)ver_ms / t_verify_ema[B], 0.25f, 2.5f);
                if (std::fabs(scale - 1.0f) > 0.18f) {
                    for (uint32_t bi = 1u; bi <= 16u; ++bi) t_verify_ema[bi] *= scale;
                } else {
                    if ((float)ver_ms < 2.0f * t_verify_ema[B]) t_verify_ema[B] = 0.85f * t_verify_ema[B] + 0.15f * (float)ver_ms;
                }
                t_verify_scaled = true;
            } else {
                if ((float)ver_ms < 2.0f * t_verify_ema[B]) t_verify_ema[B] = 0.85f * t_verify_ema[B] + 0.15f * (float)ver_ms;
            }
        }

        std::vector<uint32_t> emitted;
        emitted.reserve(8);
        uint32_t accepted = 0u;
        uint32_t win_br = 0u;
        if (n_br == 0u) {
            emitted.push_back(sample_row(0, temperature, top_p, top_k));
        } else if (temperature <= 0.0f) {
            const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
            uint32_t tok0 = am[0];
            int hit_br = -1;
            for (uint32_t b = 0u; b < n_br; ++b) {
                if (br_drafts[act_br_idx[b]][0] == tok0) { hit_br = (int)b; break; }
            }
            if (hit_br < 0) {
                emitted.push_back(tok0);
            } else {
                win_br = (uint32_t)hit_br;
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br], bo = act_br_off[win_br];
                emitted.push_back(tok0);
                accepted = 1u;
                for (uint32_t i = 1u; i < bk; ++i) {
                    uint32_t row_pred = bo + i - 1u;
                    if (am[row_pred] == br_drafts[bi][i]) {
                        emitted.push_back(br_drafts[bi][i]);
                        accepted++;
                    } else {
                        emitted.push_back(am[row_pred]);
                        break;
                    }
                }
                if (accepted == bk) emitted.push_back(am[bo + bk - 1u]);
            }
        } else {
            uint32_t cands0[4];
            for (uint32_t b = 0u; b < n_br; ++b) cands0[b] = br_drafts[act_br_idx[b]][0];
            uint32_t tok0 = 0u;
            int hit_br = verify_sample_t(0u, cands0, n_br, temperature, top_p, top_k, &tok0);
            emitted.push_back(tok0);
            if (hit_br >= 0) {
                win_br = (uint32_t)hit_br;
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br], bo = act_br_off[win_br];
                accepted = 1u;
                bool rejected = false;
                for (uint32_t i = 1u; i < bk; ++i) {
                    uint32_t row_pred = bo + i - 1u;
                    uint32_t tok = 0u;
                    int hit = verify_sample_t(row_pred, &br_drafts[bi][i], 1u, temperature, top_p, top_k, &tok);
                    emitted.push_back(tok);
                    if (hit >= 0) {
                        accepted++;
                    } else {
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) emitted.push_back(sample_row(bo + bk - 1u, temperature, top_p, top_k));
            }
        }

        slot_pos[slot] = p0 + 1u + accepted;
        if (tlay.enabled) {
            uint32_t kept_rows[8];
            kept_rows[0] = 0u;
            for (uint32_t i = 0u; i < accepted; ++i) kept_rows[1u + i] = act_br_off[win_br] + i;
            commit_general_tree_state(slot, p0, B, kept_rows, 1u + accepted);
        } else if (n_br == 1u && accepted < act_br_k[0]) {
            slot_pos[slot] = p0 + B;
            rollback_slot_conv(slot, accepted, act_br_k[0], false);
        }

        if (n_br > 0u) {
            uint32_t total_drafts = B - 1u;
            slot_acc_ema[slot] = 0.65f * slot_acc_ema[slot] + 0.35f * ((float)accepted / (float)total_drafts);
            float sum_c = 0.0f;
            for (uint32_t b = 0u; b < n_br; ++b) sum_c += std::max(br_confs[act_br_idx[b]][0], 0.03f);
            if (accepted >= 1u) {
                uint32_t bi = act_br_idx[win_br], bk = act_br_k[win_br];
                uint32_t checked_tail = std::min(bk - 1u, accepted);
                for (uint32_t j = 1u; j <= checked_tail; ++j) sum_c += std::max(br_confs[bi][j], 0.05f);
            }
            slot_acc_num[slot]  = 0.85f * slot_acc_num[slot]  + (float)accepted;
            slot_conf_den[slot] = 0.85f * slot_conf_den[slot] + sum_c;
            slot_cal[slot] = std::clamp(slot_acc_num[slot] / std::max(slot_conf_den[slot], 0.5f), 0.50f, 1.40f);
        }
        pending_obs_list[slot] = {true, slot, p0, B, 0u, accepted + 1u};
        hist_append(slot, emitted.data(), (uint32_t)emitted.size());

        stats.draft_proposed += (B - 1u);
        stats.draft_accepted += accepted;
        stats.spec_cycles++;
        stats.tokens_emitted += emitted.size();
        return emitted;
    }

    // Batched Multi-Stream Speculative DSpark (`n_active = 2..4`) with Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner!
    // 100% lossless for both T=0 (greedy) and T>0 (exact Leviathan-Chen per stream), handles arbitrary active slot subsets!
    void decode_step_dspark_batch(const uint32_t* active_slots, const uint32_t* anchor_toks, uint32_t n_active,
                                  const float* temps, const float* top_ps, const int* top_ks,
                                  uint32_t out_emitted[MAX_SLOTS][8], uint32_t out_counts[MAX_SLOTS]) {
        if (n_active == 0u) return;
        if (!has_drafter() || draft_k <= 0) {
            uint32_t out1[MAX_SLOTS];
            decode_step_batch(active_slots, anchor_toks, n_active, temps, top_ps, top_ks, out1);
            for (uint32_t r = 0; r < n_active; ++r) { out_emitted[r][0] = out1[r]; out_counts[r] = 1u; }
            return;
        }
        if (n_active == 1u) {
            auto v = decode_step_dspark(active_slots[0], anchor_toks[0], temps[0], top_ps[0], top_ks[0]);
            out_counts[0] = (uint32_t)v.size();
            for (size_t i = 0; i < v.size(); ++i) out_emitted[0][i] = v[i];
            return;
        }

        uint32_t max_k = (uint32_t)std::clamp(draft_k, 1, 7);
        // DFlash2 32K shortlist head is only 42.5 MiB -> propose full max_k=7 even at c64 (head_rows=448 <= 512)!
        // DSpark 200K head stays inside 1 BM=16 tile (n=4->k=4, n=3->k=5, n=2->k=7).
        uint32_t prop_k = weights.dflash2.loaded
                        ? max_k
                        : ((use_bayes_pruner && n_active >= 4u) ? std::min<uint32_t>(max_k, 4u)
                        : (use_bayes_pruner && n_active == 3u) ? std::min<uint32_t>(max_k, 5u)
                        : max_k);
        uint32_t p0[MAX_SLOTS] = {};
        for (uint32_t r = 0; r < n_active; ++r) p0[r] = slot_pos[active_slots[r]];

        uint32_t drafts[MAX_SLOTS][8] = {};
        float confs[MAX_SLOTS][8] = {};
        double prop_ms = 0.0;
        if (weights.dflash2.loaded) {
            prop_ms = dflash2_run_gpu(active_slots, anchor_toks, p0, n_active, prop_k);
            const uint32_t* ui    = (const uint32_t*)df2_ui.cpu_ptr;
            const float* probs    = (const float*)df2_edge_probs.cpu_ptr;
            const float* e_logits = (const float*)df2_edge_logits.cpu_ptr;
            for (uint32_t r = 0u; r < n_active; ++r) {
                uint32_t s = active_slots[r];
                bool stoch = (temps[r] > 0.0f);
                float inv_t = stoch ? (1.0f / temps[r]) : 0.0f;
                uint64_t seed = slot_seed[s];
                uint32_t prev_c = 0u;
                for (uint32_t e = 0u; e < prop_k; ++e) {
                    uint32_t row_u = (r * prop_k + e) * 16u;
                    size_t edge_off = (((size_t)r * 7u + e) * 16u + prev_c) * 16u;
                    if (!stoch) {
                        uint32_t best_c = 0u;
                        float best_p = -1.0f;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            uint32_t tok = ui[row_u + c];
                            float pr = probs[edge_off + c];
                            if (tok < VOCAB && pr > best_p) { best_p = pr; best_c = c; }
                        }
                        drafts[r][e] = ui[row_u + best_c];
                        confs[r][e]  = std::max(best_p, 0.0f);
                        prev_c = best_c;
                    } else {
                        uint64_t pkey = gumbel_pos_key(seed, p0[r] + e);
                        float sc[16];
                        float mx = -1e30f;
                        uint32_t best_c = 0u;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            uint32_t tok = ui[row_u + c];
                            if (tok < VOCAB) {
                                float g = gumbel_noise(pkey, tok);
                                sc[c] = (e_logits[edge_off + c] * inv_t + df2_gumbel_alpha * g) * df2_gumbel_beta;
                                if (sc[c] > mx) { mx = sc[c]; best_c = c; }
                            } else {
                                sc[c] = -1e30f;
                            }
                        }
                        float sum = 0.0f;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            if (sc[c] > -1e20f) sum += std::exp(sc[c] - mx);
                        }
                        drafts[r][e] = ui[row_u + best_c];
                        confs[r][e]  = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        prev_c = best_c;
                    }
                }
            }
        } else {
            prop_ms = dspark_propose_batch(active_slots, anchor_toks, p0, n_active, prop_k, drafts, confs);
        }
        max_k = prop_k;
        if (!batch_ms_scaled) prop_batch_ms_ema = (float)prop_ms;
        else                  prop_batch_ms_ema = 0.85f * prop_batch_ms_ema + 0.15f * (float)prop_ms;

        // Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner (Exact Concavity Theorem!)
        float cum_p[MAX_SLOTS][8] = {};
        for (uint32_t r = 0; r < n_active; ++r) {
            float cal = slot_cal[active_slots[r]];
            float surv = 1.0f;
            for (uint32_t j = 0; j < max_k; ++j) {
                float qj = std::clamp(cal * confs[r][j], 0.02f, 0.99f);
                surv *= qj;
                cum_p[r][j] = surv;
            }
        }
        // Move 37 R7/R9: Two-Regime Global-Max Heterogeneous Per-Stream Marginal-Gain Bayes Packing (c2..c64)!
        uint32_t kr[MAX_SLOTS] = {};
        uint32_t M_tot = n_active;
        const uint32_t MAX_BATCH_VERIFY_M = (n_active > 32u)
            ? (uint32_t)std::clamp(c64_max_m, 128, 512)
            : ((n_active > 16u)
                ? (uint32_t)std::clamp(c32_max_m, 64, 256)
                : ((n_active > 8u)
                    ? (uint32_t)std::clamp(c16_max_m, 48, 128)
                    : ((n_active > 4u)
                        ? (uint32_t)std::clamp(c8_max_m, 32, 64)
                        : (uint32_t)std::clamp(c4_max_m, 8, 32))));
        const uint32_t nax_thresh = moe_nax_min;
        auto pred_ver_ms = [&](uint32_t m) -> float {
            if (m < nax_thresh) return grp_base_ms_ema + grp_slope_ms_ema * (float)m;
            return nax_base_ms_ema + nax_slope_ms_ema * (float)m;
        };
        auto pred_cyc_ms = [&](uint32_t m) -> float {
            return pred_ver_ms(m) + prop_batch_ms_ema;
        };
        if (use_bayes_pruner && use_hetero_batch) {
            uint32_t cur_kr[MAX_SLOTS] = {};
            uint32_t best_kr[MAX_SLOTS] = {};
            uint32_t cur_M = n_active;
            uint32_t best_M = n_active;
            float cur_E = (float)n_active;
            float best_tps = cur_E / pred_cyc_ms(cur_M);
            while (cur_M < MAX_BATCH_VERIFY_M) {
                int best_r = -1;
                float best_gain = -1.0f;
                for (uint32_t r = 0; r < n_active; ++r) {
                    if (cur_kr[r] < max_k && cum_p[r][cur_kr[r]] > best_gain) {
                        best_gain = cum_p[r][cur_kr[r]];
                        best_r = (int)r;
                    }
                }
                if (best_r < 0 || best_gain <= 0.01f) break;
                cur_kr[best_r]++;
                cur_M++;
                cur_E += best_gain;
                float tps = cur_E / pred_cyc_ms(cur_M);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_M = cur_M;
                    for (uint32_t r = 0; r < n_active; ++r) best_kr[r] = cur_kr[r];
                }
            }
            for (uint32_t r = 0; r < n_active; ++r) kr[r] = best_kr[r];
            M_tot = best_M;
        } else {
            uint32_t per_k = std::min(max_k, (MAX_BATCH_VERIFY_M / n_active) - 1u);
            for (uint32_t r = 0; r < n_active; ++r) kr[r] = per_k;
            M_tot = n_active * (per_k + 1u);
        }
        // Clamp per-slot draft depth so verify NEVER writes past any slot's elastic KV span limit!
        M_tot = 0u;
        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t s = active_slots[r];
            uint32_t kv_lim = std::min(max_global_ctx, slot_kv_limit[s]);
            uint32_t max_add = (p0[r] + 1u < kv_lim) ? (kv_lim - p0[r] - 1u) : 0u;
            if (kr[r] > max_add) kr[r] = max_add;
            M_tot += kr[r] + 1u;
        }

        // Pack variable per-slot rows into contiguous [0 .. M_tot-1] batch!
        VarSlotLayout vlay{};
        vlay.enabled = true;
        uint32_t toks[512], pos[512], sl[512];
        uint32_t cur = 0u;
        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t s = active_slots[r];
            uint32_t B_r = kr[r] + 1u;
            vlay.off[r] = cur;
            vlay.cnt[r] = B_r;
            vlay.id[r]  = s;
            vlay.start_pos[r] = p0[r];
            toks[cur] = anchor_toks[r];
            pos[cur]  = p0[r];
            sl[cur]   = s;
            for (uint32_t i = 0; i < kr[r]; ++i) {
                toks[cur + 1u + i] = drafts[r][i];
                pos[cur + 1u + i]  = p0[r] + 1u + i;
                sl[cur + 1u + i]   = s;
            }
            cur += B_r;
        }

        uint32_t gtk = 0u;
        for (uint32_t r = 0; r < n_active; ++r) gtk = std::max(gtk, pick_gpu_topk(temps[r], top_ks[r], M_tot));
        double ver_ms = forward_batch(toks, pos, sl, M_tot, n_active, 0u, 0u, false, 0u,
                                      true /*save_xp*/, true /*capture_dspark*/, 2u /*all M_tot logits*/,
                                      nullptr, &vlay, nullptr, gtk);
        // Move 37 R7: Cold-spike-proof independent Two-Regime EMA calibration!
        if (ver_ms > 2.0 && ver_ms < 250.0) {
            float pred_v = pred_ver_ms(M_tot);
            if (M_tot < nax_thresh) {
                grp_ms_warmup++;
                if (grp_ms_warmup == 4) {
                    float sc = std::clamp((float)ver_ms / std::max(pred_v, 1.0f), 0.4f, 2.0f);
                    grp_base_ms_ema  *= sc;
                    grp_slope_ms_ema *= sc;
                } else if (grp_ms_warmup > 4 && (float)ver_ms < 2.0f * pred_v) {
                    float err_ms = (float)ver_ms - pred_v;
                    grp_base_ms_ema  = std::clamp(grp_base_ms_ema  + 0.03f  * err_ms, 6.0f, 40.0f);
                    grp_slope_ms_ema = std::clamp(grp_slope_ms_ema + 0.004f * err_ms, 0.3f, 3.0f);
                }
            } else {
                nax_ms_warmup++;
                if (nax_ms_warmup == 4) {
                    float sc = std::clamp((float)ver_ms / std::max(pred_v, 1.0f), 0.4f, 2.0f);
                    nax_base_ms_ema  *= sc;
                    nax_slope_ms_ema *= sc;
                } else if (nax_ms_warmup > 4 && (float)ver_ms < 2.0f * pred_v) {
                    float err_ms = (float)ver_ms - pred_v;
                    nax_base_ms_ema  = std::clamp(nax_base_ms_ema  + 0.04f  * err_ms, 18.0f, 90.0f);
                    nax_slope_ms_ema = std::clamp(nax_slope_ms_ema + 0.002f * err_ms, 0.08f, 1.2f);
                }
            }
        }

        const uint32_t* am = (const uint32_t*)argmax_buf.cpu_ptr;
        // Move 37 R10: 8-Thread Parallel T>0 Gumbel-Max Verification + Parallel Conv Rollback across c8..c64!
        bool can_par = (n_active >= 8u && (weights.dflash2.loaded || std::all_of(temps, temps + n_active, [](float t){ return t <= 0.0f; })));
        uint32_t acc_arr[MAX_SLOTS] = {};
        auto process_range = [&](uint32_t r_lo, uint32_t r_hi) {
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                uint32_t s = active_slots[r];
                uint32_t k = kr[r];
                uint32_t B_r = k + 1u;
                uint32_t off = vlay.off[r];
                slot_pos[s] = p0[r] + B_r;

                uint32_t accepted = 0u;
                uint32_t n_emit = 0u;
                if (k == 0u) {
                    out_emitted[r][n_emit++] = (weights.dflash2.loaded && temps[r] > 0.0f)
                        ? sample_row_gumbel(off, p0[r], temps[r], top_ps[r], top_ks[r], slot_seed[s])
                        : sample_row(off, temps[r], top_ps[r], top_ks[r]);
                } else if (temps[r] <= 0.0f) {
                    for (uint32_t i = 0; i < k; ++i) {
                        if (am[off + i] == drafts[r][i]) {
                            out_emitted[r][n_emit++] = drafts[r][i];
                            accepted++;
                        } else {
                            out_emitted[r][n_emit++] = am[off + i];
                            break;
                        }
                    }
                    if (accepted == k) out_emitted[r][n_emit++] = am[off + k];
                } else if (weights.dflash2.loaded) {
                    uint64_t seed = slot_seed[s];
                    bool rejected = false;
                    for (uint32_t i = 0; i < k; ++i) {
                        uint32_t tok = sample_row_gumbel(off + i, p0[r] + i, temps[r], top_ps[r], top_ks[r], seed);
                        out_emitted[r][n_emit++] = tok;
                        if (tok == drafts[r][i]) {
                            accepted++;
                        } else {
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        out_emitted[r][n_emit++] = sample_row_gumbel(off + k, p0[r] + k, temps[r], top_ps[r], top_ks[r], seed);
                    }
                } else {
                    bool rejected = false;
                    for (uint32_t i = 0; i < k; ++i) {
                        uint32_t tok = 0u;
                        int hit = verify_sample_t(off + i, &drafts[r][i], 1u, temps[r], top_ps[r], top_ks[r], &tok);
                        out_emitted[r][n_emit++] = tok;
                        if (hit >= 0) {
                            accepted++;
                        } else {
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) out_emitted[r][n_emit++] = sample_row(off + k, temps[r], top_ps[r], top_ks[r]);
                }
                out_counts[r] = n_emit;
                acc_arr[r] = accepted;

                if (accepted < k) {
                    if (use_gpu_rollback && p_rollback_conv_batch) {
                        slot_pos[s] -= (k - accepted);
                    } else {
                        rollback_slot_conv(s, accepted, k, true /*var_xp*/);
                    }
                }
                if (k > 0u) {
                    slot_acc_ema[s] = 0.65f * slot_acc_ema[s] + 0.35f * ((float)accepted / (float)k);
                    uint32_t checked = std::min(k, accepted + 1u);
                    float sum_c = 0.0f;
                    for (uint32_t i = 0; i < checked; ++i) sum_c += std::max(confs[r][i], 0.05f);
                    slot_acc_num[s]  = 0.85f * slot_acc_num[s]  + (float)accepted;
                    slot_conf_den[s] = 0.85f * slot_conf_den[s] + sum_c;
                    slot_cal[s] = std::clamp(slot_acc_num[s] / std::max(slot_conf_den[s], 0.5f), 0.50f, 1.40f);
                }
                pending_obs_list[s] = {true, s, p0[r], M_tot, off, accepted + 1u};
                hist_append(s, out_emitted[r], n_emit);
            }
        };
        if (can_par) cpu_pool.parallel_for(n_active, process_range);
        else         process_range(0u, n_active);
        if (use_gpu_rollback && p_rollback_conv_batch) {
            for (uint32_t r = 0u; r < n_active; ++r) {
                if (acc_arr[r] < kr[r]) queue_conv_rollback(active_slots[r], acc_arr[r], kr[r], true);
            }
        }
        for (uint32_t r = 0u; r < n_active; ++r) {
            stats.draft_proposed += kr[r];
            stats.draft_accepted += acc_arr[r];
            stats.tokens_emitted += out_counts[r];
        }
        stats.spec_cycles++;
    }

    void profile_r10() {
        auto time_gpu = [&](int iters, auto&& fn) -> double {
            for (int w = 0; w < 2; ++w) {
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, &tm);
                sum_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
            }
            return sum_ms / iters;
        };

        printf("\n=== MOVE 37 R10 PROFILE: c64 (M=64..384) & PREFILL 4096 ===\n");
        // 1. Full forward_batch curve for c64 (n_slots=64, M=64, 128, 192, 256, 320, 384) at pos=192
        {
            uint32_t toks[512], pos[512], sl[512];
            for (uint32_t M : {64u, 128u, 192u, 256u, 320u, 384u}) {
                VarSlotLayout vlay{};
                vlay.enabled = true;
                uint32_t ns = 64u;
                uint32_t base_c = M / ns;
                uint32_t rem_c  = M % ns;
                uint32_t cur = 0u;
                for (uint32_t r = 0u; r < ns; ++r) {
                    uint32_t cnt = base_c + (r < rem_c ? 1u : 0u);
                    vlay.off[r] = cur; vlay.cnt[r] = cnt; vlay.id[r] = r; vlay.start_pos[r] = 192u;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        toks[cur + j] = 1000u + (cur + j) * 7u;
                        pos[cur + j]  = 192u + j;
                        sl[cur + j]   = r;
                    }
                    cur += cnt;
                }
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    double ms = forward_batch(toks, pos, sl, M, ns, 0u, 0u, false, 0u, true, true, 2u, nullptr, &vlay, nullptr, 0u);
                    if (ms < best) best = ms;
                }
                printf("  [c64 forward_batch pos=192] M=%3u: %6.2f ms (%.3f ms/row)\n", M, best, best / M);
            }

            // Stage breakdown at M=256 and M=384 (pos=192, n_slots=64)
            for (uint32_t M : {256u, 384u}) {
                uint32_t ns = 64u;
                uint32_t bpr = M / ns;
                VarSlotLayout vlay{};
                vlay.enabled = true;
                std::vector<uint32_t> pos_h(M), sl_h(M), rids_h(M * TOP_K);
                for (uint32_t r = 0u; r < ns; ++r) {
                    vlay.off[r] = r * bpr; vlay.cnt[r] = bpr; vlay.id[r] = r;
                    for (uint32_t j = 0u; j < bpr; ++j) {
                        pos_h[r * bpr + j] = 192u + j;
                        sl_h[r * bpr + j]  = r;
                    }
                }
                for (uint32_t i = 0u; i < M * TOP_K; ++i) rids_h[i] = (i * 17u + (i / 8u) * 3u) % N_EXPERTS;
                std::memcpy(row_pos_buf.cpu_ptr, pos_h.data(), M * 4u);
                std::memcpy(row_slot_buf.cpu_ptr, sl_h.data(), M * 4u);
                std::memcpy(router_ids.cpu_ptr, rids_h.data(), M * TOP_K * 4u);

                auto t48 = [&](auto&& fn) {
                    return time_gpu(2, [&]{
                        for (uint32_t v = 0u; v < 48u; ++v) { fn(v, VISIT_ORDER[v]); mm_enc_barrier(ctx); }
                    });
                };
                double t_in = t48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    if (!lw.is_global && !lw.is_looped) encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 8600u, H, false);
                    else {
                        encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, M, 6552u, H, false);
                        encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, M, lw.is_global ? 1056u : 1024u, H, false);
                        encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, M, lw.is_global ? 1056u : 1024u, H, false);
                    }
                });
                double t_attn = t48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    uint32_t kv_ring = layer_kv_ring(lw.is_global);
                    uint64_t s_stride = layer_slot_kv_stride(lw.is_global);
                    InkAttnParams ap{M, 6552u, 3456u, 6528u, kv_ring, lw.is_global ? 0u : SWA_WIN, 1u, 0u, 0u, 0u, s_stride, {}, {}};
                    uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
                    mm_enc_set_pipeline(ctx, p_attn_decode_gqa3);
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
                    mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                    mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr); mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
                    mm_argtable_set_addr(at, 8, attn_out.gpu_addr); mm_argtable_set_addr(at, 9, part_o.gpu_addr);
                    mm_argtable_set_addr(at, 10, part_ml.gpu_addr); mm_argtable_set_addr(at, 11, pa);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, M * 8u, 1, 1, 96, 1, 1);
                });
                double t_attn_new = t48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    uint32_t kv_ring = layer_kv_ring(lw.is_global);
                    uint64_t s_stride = layer_slot_kv_stride(lw.is_global);
                    InkSlotAttnParams sap{64u, 6552u, 3456u, 6528u, kv_ring, lw.is_global ? 0u : SWA_WIN, s_stride, {}, {}, {}, {}};
                    for (uint32_t r = 0u; r < 64u; ++r) { sap.slot_off[r] = r * bpr; sap.slot_cnt[r] = bpr; sap.slot_id[r] = r; sap.slot_p0[r] = 192u; }
                    uint64_t pa = mm_push_constants(ctx, &sap, sizeof(sap));
                    mm_enc_set_pipeline(ctx, p_attn_verify_slot_gqa3);
                    mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
                    mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                    mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 64u * 8u, 1, 1, 256, 1, 1);
                });
                double t_o = t48([&](uint32_t v, uint32_t l) {
                    encode_bf16_linear(attn_out.gpu_addr, weights.layers[l].o_proj.gpu_addr, o_out.gpu_addr, M, H, 3072u, false);
                });
                double t_rtr_split = t48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    const uint32_t sk_r = (M <= 256u) ? 4u : 2u;
                    InkGemmParams skp{M, N_EXPERTS, H, sk_r};
                    uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                    mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m64);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, sk_partial.gpu_addr); mm_argtable_set_addr(at, 3, psk);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 4, sk_r, (M + 63u) >> 6, 128, 1, 1);
                    mm_enc_barrier(ctx);
                    InkSplitRouteParams srp{M, sk_r, moe_split_grp_max, moe_split_nax16_max,
                        (INTER + 3u) >> 2, (H + 7u) >> 3, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, (H + 511u) >> 9, 8.0f};
                    uint64_t psrp = mm_push_constants(ctx, &srp, sizeof(srp));
                    mm_enc_set_pipeline(ctx, p_router_select_sk_split);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr); mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr); mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, nax_tiles_buf.gpu_addr); mm_argtable_set_addr(at, 5, moe_sorted.gpu_addr);
                    mm_argtable_set_addr(at, 6, ind_split.gpu_addr); mm_argtable_set_addr(at, 7, psrp);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                });
                double t_rtr_par = t48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    const uint32_t sk_r = (M <= 256u) ? 4u : 2u;
                    InkGemmParams skp{M, N_EXPERTS, H, sk_r};
                    uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                    mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk_m64);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, lw.router_w.gpu_addr);
                    mm_argtable_set_addr(at, 2, sk_partial.gpu_addr); mm_argtable_set_addr(at, 3, psk);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 4, sk_r, (M + 63u) >> 6, 128, 1, 1);
                    mm_enc_barrier(ctx);
                    InkSplitRouteParams srp{M, sk_r, moe_split_grp_max, moe_split_nax16_max,
                        (INTER + 3u) >> 2, (H + 7u) >> 3, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, (H + 511u) >> 9, 8.0f};
                    uint64_t psrp = mm_push_constants(ctx, &srp, sizeof(srp));
                    mm_enc_set_pipeline(ctx, p_router_select_sk_par);
                    mm_argtable_set_addr(at, 0, sk_partial.gpu_addr); mm_argtable_set_addr(at, 1, lw.router_b.gpu_addr);
                    mm_argtable_set_addr(at, 2, router_ids.gpu_addr); mm_argtable_set_addr(at, 3, router_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, psrp);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, M, 1, 1, 32, 1, 1);
                    mm_enc_barrier(ctx);
                    mm_enc_set_pipeline(ctx, p_moe_split_tiles_par);
                    mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, ind_split.gpu_addr);
                    mm_argtable_set_addr(at, 4, psrp);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                });
                double t_moe = t48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    InkMoeParams mp_gu{M, INTER, H, TOP_K}, mp_dn{M, H, INTER, TOP_K};
                    uint64_t p_gu = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                    uint64_t p_dn = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                    const uint64_t grp_mid_addr = moe_mid.gpu_addr + (12ull << 20);
                    const uint64_t tiles_grp = nax_tiles_buf.gpu_addr, tiles_nax16 = nax_tiles_buf.gpu_addr + 512ull * 12ull, tiles_nax64 = nax_tiles_buf.gpu_addr + 1024ull * 12ull;
                    if (!lw.is_mxfp8) {
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp4);
                        mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, tiles_grp);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                        mm_argtable_set_addr(at, 6, grp_mid_addr); mm_argtable_set_addr(at, 7, p_gu);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 0ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax16);
                        mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 24ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax); mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                        mm_enc_barrier(ctx);
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp4);
                        mm_argtable_set_addr(at, 0, grp_mid_addr); mm_argtable_set_addr(at, 1, tiles_grp);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                        mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p_dn);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 12ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax16); mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 36ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax); mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    }
                });
                double t_moe_r10 = t48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    InkMoeParams mp_gu{M, INTER, H, TOP_K}, mp_dn{M, H, INTER, TOP_K};
                    uint64_t p_gu = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                    uint64_t p_dn = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                    const uint64_t grp_mid_addr = moe_mid.gpu_addr + (12ull << 20);
                    const uint64_t tiles_grp = nax_tiles_buf.gpu_addr, tiles_nax16 = nax_tiles_buf.gpu_addr + 512ull * 12ull, tiles_nax64 = nax_tiles_buf.gpu_addr + 1024ull * 12ull;
                    if (!lw.is_mxfp8) {
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp4);
                        mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, tiles_grp);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                        mm_argtable_set_addr(at, 6, grp_mid_addr); mm_argtable_set_addr(at, 7, p_gu);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 0ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax16);
                        mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, tiles_nax16);
                        mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 24ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax64_r10); mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 48ull, 128, 1, 1);
                        mm_enc_barrier(ctx);
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp4);
                        mm_argtable_set_addr(at, 0, grp_mid_addr); mm_argtable_set_addr(at, 1, tiles_grp);
                        mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                        mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p_dn);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 12ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax16); mm_argtable_set_addr(at, 0, moe_mid.gpu_addr);
                        mm_argtable_set_addr(at, 1, tiles_nax16); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 36ull, 128, 1, 1);
                        mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax64_r10); mm_argtable_set_addr(at, 1, tiles_nax64);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_split.gpu_addr + 60ull, 128, 1, 1);
                    }
                });
                double t_unemb = time_gpu(3, [&]{
                    InkGemmParams gp{M, VOCAB, H, 1u}; uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
                    mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                    mm_enc_set_argtable(ctx, at); mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_m128_out);
                    mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
                });
                printf("  [c64 M=%3u 48v] in=%.2f attn=%.2f->%.2f o=%.2f rtr=%.2f->%.2f moe44=%.2f->%.2f unemb=%.2f\n",
                       M, t_in, t_attn, t_attn_new, t_o, t_rtr_split, t_rtr_par, t_moe, t_moe_r10, t_unemb);
            }
        }

        // 2. DFlash2 c16/c32/c64 propose breakdown
        if (weights.dflash2.loaded) {
            uint32_t act_s[64], anc_t[64], anc_p[64];
            for (uint32_t i = 0u; i < 64u; ++i) { act_s[i] = i; anc_t[i] = 100u + i; anc_p[i] = 192u; df2_from[i] = 0u; }
            for (uint32_t ns : {16u, 32u, 64u}) {
                // With realistic pending_obs (4 rows per slot)
                for (uint32_t i = 0u; i < ns; ++i) pending_obs_list[i] = {true, i, 188u, ns * 6u, i * 6u, 4u};
                double t_with_obs = dflash2_run_gpu(act_s, anc_t, anc_p, ns, 7u);
                double t_no_obs   = dflash2_run_gpu(act_s, anc_t, anc_p, ns, 7u);
                printf("  [DF2 ns=%2u M=%3u hr=%3u] with_obs(4/sl)=%.2f ms | no_obs=%.2f ms | obs_delta=%.2f ms\n",
                       ns, ns * 8u, ns * 7u, t_with_obs, t_no_obs, t_with_obs - t_no_obs);
            }
        }

        // 3. Prefill M=4096 complete kernel breakdown (comparing nax64_sb vs nax128_bk128!)
        {
            constexpr uint32_t M = 4096u;
            const auto& l0 = weights.layers[0];
            const auto& l5 = weights.layers[5];
            const auto& l20 = weights.layers[20];
            std::vector<uint32_t> pos_h(M), sl_h(M, 0), rids_h(M * TOP_K);
            for (uint32_t i = 0; i < M; ++i) pos_h[i] = i;
            for (uint32_t i = 0; i < M * TOP_K; ++i) rids_h[i] = (i * 17u) % N_EXPERTS;
            std::memcpy(row_pos_buf.cpu_ptr, pos_h.data(), M * 4u);
            std::memcpy(row_slot_buf.cpu_ptr, sl_h.data(), M * 4u);
            std::memcpy(router_ids.cpu_ptr, rids_h.data(), M * TOP_K * 4u);

            auto build_t = [&](uint32_t tm) {
                InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, tm};
                mm_cmd_begin(ctx); mm_enc_begin(ctx);
                uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
                mm_enc_set_pipeline(ctx, p_nax_tiles);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pnb);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
            };
            InkMoeParams mp_gu{M, INTER, H, TOP_K}, mp_dn{M, H, INTER, TOP_K};
            build_t(128u);
            double t_nv128_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax128);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 256, 1, 1);
            });
            double t_nv128_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax128);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 256, 1, 1);
            });
            build_t(64u);
            double t_nv64r_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax64_r10);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
            });
            double t_nv64r_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax64_r10);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
            });
            build_t(128u);
            printf("  [PF 4096 NV64_R10 vs NV128] nv64_r10=%.2f+%.2f (x44=%.0fms) vs nv128=%.2f+%.2f (x44=%.0fms)\n",
                   t_nv64r_gu, t_nv64r_dn, 44.0*(t_nv64r_gu+t_nv64r_dn), t_nv128_gu, t_nv128_dn, 44.0*(t_nv128_gu+t_nv128_dn));
            double t_mx128_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax128);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l20.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 256, 1, 1);
            });
            double t_mx128_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax128);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l20.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 256, 1, 1);
            });
            double t_qkv_prep = time_gpu(3, [&]{
                InkPrepParams pp{M, 8600u, 5120u, SWA_RING, 2u, 8192u, 0.1f, 0u, (uint64_t)HKV * SWA_RING * HD};
                uint64_t pa = mm_push_constants(ctx, &pp, sizeof(pp));
                mm_enc_set_pipeline(ctx, p_qkv_prep);
                mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr); mm_argtable_set_addr(at, 1, k_conv_out.gpu_addr);
                mm_argtable_set_addr(at, 2, v_conv_out.gpu_addr); mm_argtable_set_addr(at, 3, l0.q_scale.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.r_scale.gpu_addr); mm_argtable_set_addr(at, 5, row_pos_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, row_slot_buf.gpu_addr); mm_argtable_set_addr(at, 7, q_buf.gpu_addr);
                mm_argtable_set_addr(at, 8, r_buf.gpu_addr); mm_argtable_set_addr(at, 9, k_cache[0].gpu_addr);
                mm_argtable_set_addr(at, 10, v_cache[0].gpu_addr); mm_argtable_set_addr(at, 11, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, M, 40, 1, 128, 1, 1);
            });
            double t_gather = time_gpu(3, [&]{
                InkGemmParams gp_g{M * TOP_K, TOP_K, H, 0u}; uint64_t pg_g = mm_push_constants(ctx, &gp_g, sizeof(gp_g));
                mm_enc_set_pipeline(ctx, p_moe_gather);
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_down.gpu_addr); mm_argtable_set_addr(at, 3, pg_g);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 511u) >> 9, M * TOP_K, 1, 64, 1, 1);
            });
            double t_comb = time_gpu(3, [&]{
                InkConvParams cp{M, H, H, 0u, 0u, 3u * H, 1u, M, {}, {}, {0}, {}};
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_moe_combine_sconv_pf);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, router_w.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.mlp_sconv.gpu_addr); mm_argtable_set_addr(at, 3, mlp_conv_st[0].gpu_addr);
                mm_argtable_set_addr(at, 4, res_buf.gpu_addr); mm_argtable_set_addr(at, 5, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 6, xp_mlp[0].gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, (M + 63u) >> 6, 1, 64, 1, 1);
            });
            double t_nax_t = time_gpu(3, [&]{
                InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 128u};
                uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
                mm_enc_set_pipeline(ctx, p_nax_tiles);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pnb);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            });
            double t_flash_g16 = time_gpu(3, [&]{
                InkFlashParams fp{M, 12288u, 6552u, 3456u, 6528u, layer_kv_ring(true), 0u, 0u, 0ull};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l5.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[5].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[5].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, M / 32u, HQ, 1, 128, 1, 1);
            });
            printf("  [PF 4096 EXTRA] nv128=%.2f+%.2f (x44=%.0fms) | mx128=%.2f+%.2f (x4=%.0fms) | qkv_prep=%.2f (x48=%.0fms) | gather=%.2f (x48=%.0fms) | comb=%.2f (x48=%.0fms) | nax_tiles=%.2f (x48=%.0fms) | flash_glob@16K=%.2f (x8=%.0fms)\n",
                   t_nv128_gu, t_nv128_dn, 44.0 * (t_nv128_gu + t_nv128_dn),
                   t_mx128_gu, t_mx128_dn, 4.0 * (t_mx128_gu + t_mx128_dn),
                   t_qkv_prep, 48.0 * t_qkv_prep, t_gather, 48.0 * t_gather,
                   t_comb, 48.0 * t_comb, t_nax_t, 48.0 * t_nax_t,
                   t_flash_g16, 8.0 * t_flash_g16);
        }
    }

    void profile_breakdown() {
        auto time_gpu = [&](int iters, auto&& fn) -> double {
            for (int w = 0; w < 2; ++w) {
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double sum_ms = 0.0;
            for (int it = 0; it < iters; ++it) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx); mm_enc_begin(ctx); fn(); mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, &tm);
                sum_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
            }
            return sum_ms / iters;
        };

        const auto& l0 = weights.layers[0];
        const auto& l20 = weights.layers[20];
        uint32_t ids_host[64];
        for (int t = 0; t < 8; ++t) for (int k = 0; k < 8; ++k) ids_host[t * 8 + k] = (uint32_t)((k * 13 + (t / 2) * 11) % N_EXPERTS);
        std::memcpy(router_ids.cpu_ptr, ids_host, sizeof(ids_host));

        // Pre-warm GPU DVFS clocks to peak frequency before measuring B=1!
        for (int w = 0; w < 16; ++w) {
            mm_cmd_begin(ctx); mm_enc_begin(ctx);
            InkGemmParams gp{1u, VOCAB, H, 1u};
            uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
            mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
            mm_enc_set_argtable(ctx, at);
            mm_enc_set_pipeline(ctx, p_unembed_nax); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, 1, 1, 128, 1, 1);
            mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
        }

        printf("\n=== SILICON KERNEL PROFILE (M5 Max GPU timestamps, WARMED) ===\n");
        for (uint32_t B : {1u, 2u, 4u, 5u, 6u, 8u}) {
            if (B > 1u) {
                InkBucketParams bp{B * TOP_K, N_EXPERTS, (INTER + 3u) >> 2, (H + 7u) >> 3};
                mm_cmd_begin(ctx); mm_enc_begin(ctx);
                uint64_t pb = mm_push_constants(ctx, &bp, sizeof(bp));
                mm_enc_set_pipeline(ctx, p_buckets);
                mm_argtable_set_addr(at, 0, router_ids.gpu_addr);
                mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr);
                mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                mm_argtable_set_addr(at, 4, ind_down.gpu_addr);
                mm_argtable_set_addr(at, 5, pb);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
            }
            double t_in   = time_gpu(5, [&]{ encode_bf16_linear(norm_q.gpu_addr, l0.in_proj.gpu_addr, in_proj_out.gpu_addr, B, 8600u, H); });
            double t_o    = time_gpu(5, [&]{ encode_bf16_linear(attn_out.gpu_addr, l0.o_proj.gpu_addr, o_out.gpu_addr, B, H, 3072u); });
            InkMoeParams mp_gu{B, INTER, H, TOP_K}, mp_dn{B, H, INTER, TOP_K};
            double t_nv_gu = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l0.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.phi13.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                }
            });
            double t_nv_dn = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l0.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.phi2.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                    mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                }
            });
            double t_mx_gu = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l20.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, l20.w13_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_mid.gpu_addr); mm_argtable_set_addr(at, 5, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp);
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w13_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l20.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                }
            });
            double t_mx_dn = time_gpu(5, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                if (B == 1u) {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, l20.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, l20.w2_s.gpu_addr);
                    mm_argtable_set_addr(at, 4, moe_down.gpu_addr); mm_argtable_set_addr(at, 5, p);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp);
                    mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w2_w.gpu_addr);
                    mm_argtable_set_addr(at, 4, l20.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                    mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                }
            });
            double t_unemb = time_gpu(5, [&]{
                InkGemmParams gp{B, VOCAB, H, 1u};
                uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
                mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                mm_enc_set_argtable(ctx, at);
                mm_enc_set_pipeline(ctx, p_unembed_nax); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
            });
            uint32_t n_act = (B == 1u) ? 8u : ((const uint32_t*)ind_gu.cpu_ptr)[1];
            double proj_tot = 48.0 * (t_in + t_o) + 44.0 * (t_nv_gu + t_nv_dn) + 4.0 * (t_mx_gu + t_mx_dn) + t_unemb;
            printf("[B=%u act=%u] in=%.3f o=%.3f | nv=%.3f+%.3f | mx=%.3f+%.3f | unemb=%.3f | sum=%.2fms\n",
                   B, n_act, t_in, t_o, t_nv_gu, t_nv_dn, t_mx_gu, t_mx_dn, t_unemb, proj_tot);
        }
        if (weights.dspark.loaded) {
            double t_mk = time_gpu(5, [&]{
                uint32_t ng = (VOCAB + 255u) / 256u;
                InkMarkovLogitsParams lp{VOCAB, 0u, ng, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q8);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q8.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.fold_w_sc.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr); mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr); mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, ng, 1, 1, 256, 1, 1);
            });
            double t_mk4 = time_gpu(5, [&]{
                uint32_t ng = (VOCAB + 255u) / 256u;
                InkMarkovLogitsParams lp{VOCAB, 0u, ng, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_dsp_mk_logits_q4);
                mm_argtable_set_addr(at, 0, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.fold_w_q4.gpu_addr);
                mm_argtable_set_addr(at, 2, weights.dspark.fold_w_q4_sc.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.fold_b.gpu_addr);
                mm_argtable_set_addr(at, 4, dsp_latent.gpu_addr); mm_argtable_set_addr(at, 5, dsp_grp_val.gpu_addr);
                mm_argtable_set_addr(at, 6, dsp_grp_idx.gpu_addr); mm_argtable_set_addr(at, 7, dsp_grp_sum.gpu_addr);
                mm_argtable_set_addr(at, 8, pl);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, ng, 1, 1, 256, 1, 1);
            });
            printf("[DSpark B=8] mk_logits_q8=%.3fms (x7=%.2fms) | mk_logits_q4=%.3fms (x7=%.2fms)\n", t_mk, 7.0 * t_mk, t_mk4, 7.0 * t_mk4);
        }

        // Prefill M=4096 Stage Breakdown (GPU timestamps!)
        {
            constexpr uint32_t M = 4096u;
            const auto& l5 = weights.layers[5]; // global
            const auto& l6 = weights.layers[6]; // looped local
            std::vector<uint32_t> pos_h(M), sl_h(M, 0), rids_h(M * TOP_K);
            for (uint32_t i = 0; i < M; ++i) pos_h[i] = i;
            for (uint32_t i = 0; i < M * TOP_K; ++i) rids_h[i] = (i * 17u) % N_EXPERTS;
            std::memcpy(row_pos_buf.cpu_ptr, pos_h.data(), M * 4u);
            std::memcpy(row_slot_buf.cpu_ptr, sl_h.data(), M * 4u);
            std::memcpy(router_ids.cpu_ptr, rids_h.data(), M * TOP_K * 4u);

            InkNaxBucketParams nbp{M * TOP_K, (2u * INTER + 63u) >> 6, (H + 63u) >> 6, 0u};
            mm_cmd_begin(ctx); mm_enc_begin(ctx);
            uint64_t pnb = mm_push_constants(ctx, &nbp, sizeof(nbp));
            mm_enc_set_pipeline(ctx, p_nax_tiles);
            mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, moe_sorted.gpu_addr);
            mm_argtable_set_addr(at, 2, nax_tiles_buf.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
            mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pnb);
            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);

            double t_in = time_gpu(3, [&]{ encode_bf16_linear(norm_q.gpu_addr, l0.in_proj.gpu_addr, in_proj_out.gpu_addr, M, 8600u, H); });
            double t_o  = time_gpu(3, [&]{ encode_bf16_linear(attn_out.gpu_addr, l0.o_proj.gpu_addr, o_out.gpu_addr, M, H, 3072u); });
            double t_sconv_h = time_gpu(3, [&]{
                InkConvParams cp{M, H, H, 0u, 2u | 8u, 3u * H, 1u, M, {}, {}, {0,1,2,3,4,5,6,7}, {}};
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_short_conv_prefill);
                mm_argtable_set_addr(at, 0, o_out.gpu_addr); mm_argtable_set_addr(at, 1, l0.attn_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, attn_conv_st[0].gpu_addr); mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
                mm_argtable_set_addr(at, 4, res_buf.gpu_addr); mm_argtable_set_addr(at, 5, xp_attn[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pa); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, (M + 63u) >> 6, 1, 64, 1, 1);
            });
            double t_sconv_kv = time_gpu(3, [&]{
                InkConvParams cp{M, 1024u, 8600u, 3072u, 0u, 3u * 1024u, 1u, M, {}, {}, {0,1,2,3,4,5,6,7}, {}};
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_enc_set_pipeline(ctx, p_short_conv_prefill);
                mm_argtable_set_addr(at, 0, in_proj_out.gpu_addr); mm_argtable_set_addr(at, 1, l0.k_sconv.gpu_addr);
                mm_argtable_set_addr(at, 2, k_conv_st[0].gpu_addr); mm_argtable_set_addr(at, 3, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 4, k_conv_out.gpu_addr); mm_argtable_set_addr(at, 5, xp_k[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pa); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 16, (M + 63u) >> 6, 1, 64, 1, 1);
            });
            double t_flash_loc = time_gpu(3, [&]{
                InkFlashParams fp{M, 0u, 8600u, 5504u, 8576u, SWA_RING, SWA_WIN, 0u, 0ull};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l0.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[0].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[0].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, M / 32u, HQ, 1, 128, 1, 1);
            });
            double t_flash_glob = time_gpu(3, [&]{
                InkFlashParams fp{M, 0u, 6552u, 3456u, 6528u, layer_kv_ring(true), 0u, 0u, 0ull};
                uint64_t pa = mm_push_constants(ctx, &fp, sizeof(fp));
                mm_enc_set_pipeline(ctx, p_attn_prefill_flash_nax);
                mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, l5.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[5].gpu_addr);
                mm_argtable_set_addr(at, 4, v_cache[5].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                mm_argtable_set_addr(at, 6, attn_out.gpu_addr); mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, M / 32u, HQ, 1, 128, 1, 1);
            });
            double t_ctrl_apply = time_gpu(3, [&]{
                InkLoopParams lp{M, 0u, M, 0u};
                uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                mm_enc_set_pipeline(ctx, p_ctrl_apply_nax);
                mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr); mm_argtable_set_addr(at, 1, msg_4_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, ctrl_state[0].gpu_addr); mm_argtable_set_addr(at, 3, l6.ctrl[0].forget_wt.gpu_addr);
                mm_argtable_set_addr(at, 4, l6.ctrl[0].gain_wt.gpu_addr); mm_argtable_set_addr(at, 5, ctrl_mixed[0].gpu_addr);
                mm_argtable_set_addr(at, 6, pl);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
            });
            InkMoeParams mp_gu{M, INTER, H, TOP_K}, mp_dn{M, H, INTER, TOP_K};
            double t_nv_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_nv_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi13.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
            });
            double t_nv_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_nv_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l0.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l0.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, l0.phi2.gpu_addr);
                mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, p);
                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
            });
            double t_mx_gu = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                mm_enc_set_pipeline(ctx, p_moe_gu_mx_nax);
                mm_argtable_set_addr(at, 0, moe_down.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w13_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l20.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
            });
            double t_mx_dn = time_gpu(3, [&]{
                uint64_t p = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                mm_enc_set_pipeline(ctx, p_moe_dn_mx_nax);
                mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, nax_tiles_buf.gpu_addr);
                mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, l20.w2_w.gpu_addr);
                mm_argtable_set_addr(at, 4, l20.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                mm_argtable_set_addr(at, 6, p); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
            });
            printf("[PREFILL 4096] in=%.2f o=%.2f | sconv_h=%.2f (x96=%.0fms) sconv_kv=%.2f (x96=%.0fms) | flash_loc=%.2f (x40=%.0fms) flash_glob=%.2f (x8=%.0fms) | ctrl_apply=%.2f (x96=%.0fms) | nv=%.2f+%.2f (x44=%.0fms) | mx=%.2f+%.2f (x4=%.0fms)\n",
                   t_in, t_o, t_sconv_h, 96.0 * t_sconv_h, t_sconv_kv, 96.0 * t_sconv_kv,
                   t_flash_loc, 40.0 * t_flash_loc, t_flash_glob, 8.0 * t_flash_glob,
                   t_ctrl_apply, 96.0 * t_ctrl_apply,
                   t_nv_gu, t_nv_dn, 44.0 * (t_nv_gu + t_nv_dn),
                   t_mx_gu, t_mx_dn, 4.0 * (t_mx_gu + t_mx_dn));

            // Full end-to-end verify curve (B=1..32) + Prefill 4096 wall timing!
            printf("\n=== FULL END-TO-END FORWARD_BATCH LATENCY CURVE ===\n");
            uint32_t ft[32], fp_pos[32], fsl[32];
            for (uint32_t i = 0; i < 32; ++i) { ft[i] = 1000u + i * 7u; fp_pos[i] = 64u + i; fsl[i] = 0u; }
            for (uint32_t B : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 24u, 32u}) {
                reset_slot(0); slot_pos[0] = 64u;
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    double ms = forward_batch(ft, fp_pos, fsl, B, 1u, B, 0u, false, 64u, (B > 1u), true, (B > 1u) ? 2u : 1u);
                    if (ms < best) best = ms;
                }
                printf("  B=%2u: %6.2f ms\n", B, best);
            }
            std::vector<uint32_t> pf_toks(4096u, 1234u);
            for (uint32_t i = 0; i < 4096u; ++i) pf_toks[i] = 500u + (i * 31u) % 50000u;
            reset_slot(0);
            auto tp0 = std::chrono::steady_clock::now();
            prefill(0, pf_toks.data(), 4096u, 0.0f, 1.0f, 0, false);
            double pf_no_dsp = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            reset_slot(0);
            auto tp1 = std::chrono::steady_clock::now();
            prefill(0, pf_toks.data(), 4096u, 0.0f, 1.0f, 0, true);
            double pf_with_dsp = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp1).count();
            printf("  FULL prefill(4096): no_dspark=%.1f ms (%.1f tok/s) | with_dspark(1024)=%.1f ms (%.1f tok/s) | dspark_obs_delta=%.1f ms\n",
                   pf_no_dsp, 4096.0 / (pf_no_dsp * 1e-3),
                   pf_with_dsp, 4096.0 / (pf_with_dsp * 1e-3),
                   pf_with_dsp - pf_no_dsp);

            // Real 48-visit cold-DRAM category breakdown at B=1 and B=8!
            printf("\n=== REAL 48-VISIT COLD-DRAM STAGE BREAKDOWN (B=1 & B=8) ===\n");
            for (uint32_t B : {1u, 4u, 8u}) {
                // Prepare realistic diverse router_ids (32 unique experts for B=8)
                for (uint32_t t = 0; t < B; ++t) for (uint32_t k = 0; k < 8u; ++k)
                    ids_host[t * 8 + k] = (uint32_t)((k * 13u + t * 5u) % N_EXPERTS);
                std::memcpy(router_ids.cpu_ptr, ids_host, B * 8u * 4u);
                if (B > 1u) {
                    InkBucketParams bp{B * TOP_K, N_EXPERTS, (INTER + 3u) >> 2, (H + 7u) >> 3};
                    mm_cmd_begin(ctx); mm_enc_begin(ctx);
                    uint64_t pb = mm_push_constants(ctx, &bp, sizeof(bp));
                    mm_enc_set_pipeline(ctx, p_buckets);
                    mm_argtable_set_addr(at, 0, router_ids.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                    mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, ind_gu.gpu_addr);
                    mm_argtable_set_addr(at, 4, ind_down.gpu_addr); mm_argtable_set_addr(at, 5, pb);
                    mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    mm_enc_end(ctx); mm_cmd_submit_and_wait(ctx, nullptr);
                }
                auto time_48 = [&](auto&& per_visit_fn) -> double {
                    return time_gpu(2, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            per_visit_fn(v, VISIT_ORDER[v]);
                            mm_enc_barrier(ctx);
                        }
                    });
                };
                double c_in = time_48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    if (!lw.is_global && !lw.is_looped) encode_bf16_linear(norm_q.gpu_addr, lw.in_proj.gpu_addr, in_proj_out.gpu_addr, B, 8600u, H, false);
                    else {
                        encode_bf16_linear(norm_q.gpu_addr, lw.q_proj.gpu_addr, in_proj_out.gpu_addr, B, 6552u, H, false);
                        encode_bf16_linear(norm_k.gpu_addr, lw.k_proj.gpu_addr, k_proj_out.gpu_addr, B, lw.is_global ? 1056u : 1024u, H, false);
                        encode_bf16_linear(norm_v.gpu_addr, lw.v_proj.gpu_addr, v_proj_out.gpu_addr, B, lw.is_global ? 1056u : 1024u, H, false);
                    }
                });
                double c_o = time_48([&](uint32_t v, uint32_t l) {
                    encode_bf16_linear(attn_out.gpu_addr, weights.layers[l].o_proj.gpu_addr, o_out.gpu_addr, B, H, 3072u, false);
                });
                double c_moe = time_48([&](uint32_t v, uint32_t l) {
                    const auto& lw = weights.layers[l];
                    InkMoeParams mp_gu{B, INTER, H, TOP_K}, mp_dn{B, H, INTER, TOP_K};
                    uint64_t pg = mm_push_constants(ctx, &mp_gu, sizeof(mp_gu));
                    uint64_t pd = mm_push_constants(ctx, &mp_dn, sizeof(mp_dn));
                    if (B == 1u) {
                        if (!lw.is_mxfp8) {
                            mm_enc_set_pipeline(ctx, p_moe_gu_nv_b1);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.phi13.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                            mm_argtable_set_addr(at, 6, pg); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_nv_b1);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.phi2.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                            mm_argtable_set_addr(at, 6, pd); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                        } else {
                            mm_enc_set_pipeline(ctx, p_moe_gu_mx_b1);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w13_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, moe_mid.gpu_addr); mm_argtable_set_addr(at, 5, pg);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (INTER + 3u) >> 2, TOP_K, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_mx_b1);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, router_ids.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.w2_w.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_s.gpu_addr);
                            mm_argtable_set_addr(at, 4, moe_down.gpu_addr); mm_argtable_set_addr(at, 5, pd);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 7u) >> 3, TOP_K, 1, 128, 1, 1);
                        }
                    } else {
                        if (!lw.is_mxfp8) {
                            mm_enc_set_pipeline(ctx, p_moe_gu_nv_grp);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi13.gpu_addr);
                            mm_argtable_set_addr(at, 6, moe_mid.gpu_addr); mm_argtable_set_addr(at, 7, pg);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_nv_grp);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, lw.phi2.gpu_addr);
                            mm_argtable_set_addr(at, 6, moe_down.gpu_addr); mm_argtable_set_addr(at, 7, pd);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                        } else {
                            mm_enc_set_pipeline(ctx, p_moe_gu_mx_grp);
                            mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w13_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w13_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_mid.gpu_addr);
                            mm_argtable_set_addr(at, 6, pg); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, ind_gu.gpu_addr, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            mm_enc_set_pipeline(ctx, p_moe_dn_mx_grp);
                            mm_argtable_set_addr(at, 0, moe_mid.gpu_addr); mm_argtable_set_addr(at, 1, moe_offsets.gpu_addr);
                            mm_argtable_set_addr(at, 2, moe_sorted.gpu_addr); mm_argtable_set_addr(at, 3, lw.w2_w.gpu_addr);
                            mm_argtable_set_addr(at, 4, lw.w2_s.gpu_addr); mm_argtable_set_addr(at, 5, moe_down.gpu_addr);
                            mm_argtable_set_addr(at, 6, pd); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, ind_down.gpu_addr, 128, 1, 1);
                        }
                    }
                });
                double c_ctrl = time_gpu(2, [&]{
                    for (uint32_t v = 18u; v < 42u; ++v) {
                        const auto& lw = weights.layers[VISIT_ORDER[v]];
                        InkLoopParams lp{B, 0u, B, lw.is_global ? 1u : 0u};
                        uint64_t pl = mm_push_constants(ctx, &lp, sizeof(lp));
                        mm_enc_set_pipeline(ctx, p_ctrl_down_qkv_b16);
                        mm_argtable_set_addr(at, 0, ctrl_mixed[0].gpu_addr); mm_argtable_set_addr(at, 1, ctrl_mixed[1].gpu_addr);
                        mm_argtable_set_addr(at, 2, ctrl_mixed[2].gpu_addr); mm_argtable_set_addr(at, 3, lw.ctrl[0].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, lw.ctrl[1].down_w.gpu_addr); mm_argtable_set_addr(at, 5, lw.ctrl[2].down_w.gpu_addr);
                        mm_argtable_set_addr(at, 6, ctrl_state[0].gpu_addr); mm_argtable_set_addr(at, 7, ctrl_state[1].gpu_addr);
                        mm_argtable_set_addr(at, 8, ctrl_state[2].gpu_addr); mm_argtable_set_addr(at, 9, pl);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 64, 3, 1, 128, 1, 1); mm_enc_barrier(ctx);
                        mm_enc_set_pipeline(ctx, p_ctrl_mix_qkv_h);
                        mm_argtable_set_addr(at, 0, ar_out_f32[0].gpu_addr); mm_argtable_set_addr(at, 1, ar_out_f32[1].gpu_addr);
                        mm_argtable_set_addr(at, 2, ar_out_f32[2].gpu_addr); mm_argtable_set_addr(at, 3, msg_4_buf.gpu_addr);
                        mm_argtable_set_addr(at, 4, ctrl_state[0].gpu_addr); mm_argtable_set_addr(at, 5, ctrl_state[1].gpu_addr);
                        mm_argtable_set_addr(at, 6, ctrl_state[2].gpu_addr); mm_argtable_set_addr(at, 7, lw.ctrl[0].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 8, lw.ctrl[0].gain_wt.gpu_addr); mm_argtable_set_addr(at, 9, lw.ctrl[1].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 10, lw.ctrl[1].gain_wt.gpu_addr); mm_argtable_set_addr(at, 11, lw.ctrl[2].forget_wt.gpu_addr);
                        mm_argtable_set_addr(at, 12, lw.ctrl[2].gain_wt.gpu_addr); mm_argtable_set_addr(at, 13, ctrl_mixed[0].gpu_addr);
                        mm_argtable_set_addr(at, 14, ctrl_mixed[1].gpu_addr); mm_argtable_set_addr(at, 15, ctrl_mixed[2].gpu_addr);
                        mm_argtable_set_addr(at, 16, pl); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 36, 3u * B, 1, 64, 1, 1); mm_enc_barrier(ctx);
                    }
                });
                double c_un = time_gpu(3, [&]{
                    InkGemmParams gp{B, VOCAB, H, 1u}; uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                    mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.unembed.gpu_addr);
                    mm_argtable_set_addr(at, 2, logits_buf.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                    mm_enc_set_argtable(ctx, at); mm_enc_set_pipeline(ctx, p_unembed_nax);
                    mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
                });
                double c_full = forward_batch(ft, fp_pos, fsl, B, 1u, B, 0u, false, 64u, (B > 1u), true, (B > 1u) ? 2u : 1u);
                uint32_t n_act = (B == 1u) ? 8u : ((const uint32_t*)ind_gu.cpu_ptr)[1];
                printf("  [B=%u act=%2u] in48=%.2f o48=%.2f moe48=%.2f ctrl24=%.2f unemb=%.2f | sum=%.2f vs FULL=%.2f ms (other=%.2f ms)\n",
                       B, n_act, c_in, c_o, c_moe, c_ctrl, c_un, c_in + c_o + c_moe + c_ctrl + c_un, c_full,
                       c_full - (c_in + c_o + c_moe + c_ctrl + c_un));
            }

            // X-ray breakdown of DFlash2 propose (c1 M=8/k=7 AND c4 M=32/k=7)!
            if (weights.dflash2.loaded) {
                printf("\n=== X-RAY: DFLASH2-NVFP4 PROPOSE BREAKDOWN ===\n");
                for (uint32_t ns : {1u, 4u}) {
                    uint32_t M_df = ns * DF2_BLOCK;
                    uint32_t m_tiles = (M_df + 15u) >> 4;
                    uint32_t hr = ns * 7u;
                    auto t_convp = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                            encode_bf16_linear(df2_x.gpu_addr, weights.dflash2.layers[dl].attn_conv_proj.gpu_addr, df2_dyn.gpu_addr, M_df, 576u, H, false);
                            encode_bf16_linear(df2_x.gpu_addr, weights.dflash2.layers[dl].mlp_conv_proj.gpu_addr, df2_dyn.gpu_addr, M_df, 576u, H, false);
                            mm_enc_barrier(ctx);
                        }
                    });
                    auto t_qkv = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                            const auto& lw = weights.dflash2.layers[dl];
                            InkNvfp4Params np{M_df, 6144u, H, lw.qkv.split1, lw.qkv.split2, 0u, lw.qkv.s2[0], lw.qkv.s2[1], lw.qkv.s2[2], 0u};
                            uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                            mm_enc_set_pipeline(ctx, p_gemm_nvfp4_bf16_nax);
                            mm_argtable_set_addr(at, 0, df2_xc.gpu_addr); mm_argtable_set_addr(at, 1, lw.qkv.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.qkv.s.gpu_addr); mm_argtable_set_addr(at, 3, df2_qkv.gpu_addr);
                            mm_argtable_set_addr(at, 4, pn); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (6144u + 63u) >> 6, m_tiles, 1, 128, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    auto t_o = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                            const auto& lw = weights.dflash2.layers[dl];
                            InkNvfp4Params np{M_df, H, 4096u, 0xFFFFFFFFu, 0xFFFFFFFFu, 2u, lw.o_proj.s2[0], 1.0f, 1.0f, 0u};
                            uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                            mm_enc_set_pipeline(ctx, p_gemm_nvfp4_nax_sk);
                            mm_argtable_set_addr(at, 0, df2_attn_out.gpu_addr); mm_argtable_set_addr(at, 1, lw.o_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.o_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, sk_partial.gpu_addr);
                            mm_argtable_set_addr(at, 4, pn); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 2u, m_tiles, 128, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    auto t_gu = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                            const auto& lw = weights.dflash2.layers[dl];
                            InkNvfp4Params np{M_df, 2u * DF2_INTER, H, lw.gu.split1, lw.gu.split2, 0u, lw.gu.s2[0], lw.gu.s2[1], 1.0f, 0u};
                            uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                            mm_enc_set_pipeline(ctx, p_gemm_nvfp4_bf16_nax);
                            mm_argtable_set_addr(at, 0, df2_xc.gpu_addr); mm_argtable_set_addr(at, 1, lw.gu.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.gu.s.gpu_addr); mm_argtable_set_addr(at, 3, df2_gu.gpu_addr);
                            mm_argtable_set_addr(at, 4, pn); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (2u * DF2_INTER + 63u) >> 6, m_tiles, 1, 128, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    auto t_dn = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DF2_LAYERS; ++dl) {
                            const auto& lw = weights.dflash2.layers[dl];
                            InkNvfp4Params np{M_df, H, DF2_INTER, 0xFFFFFFFFu, 0xFFFFFFFFu, 4u, lw.down_proj.s2[0], 1.0f, 1.0f, 0u};
                            uint64_t pn = mm_push_constants(ctx, &np, sizeof(np));
                            mm_enc_set_pipeline(ctx, p_gemm_nvfp4_nax_sk);
                            mm_argtable_set_addr(at, 0, df2_act.gpu_addr); mm_argtable_set_addr(at, 1, lw.down_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.down_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, sk_partial.gpu_addr);
                            mm_argtable_set_addr(at, 4, pn); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 4u, m_tiles, 128, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    auto t_head = time_gpu(5, [&]{
                        InkQ4Params qp{hr, DF2_SHORTLIST, H, 0u}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                        mm_enc_set_pipeline(ctx, p_gemm_q4_nax);
                        mm_argtable_set_addr(at, 0, df2_head_in.gpu_addr); mm_argtable_set_addr(at, 1, weights.dflash2.q4_shortlist.w.gpu_addr);
                        mm_argtable_set_addr(at, 2, weights.dflash2.q4_shortlist.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dflash2.q4_shortlist.b.gpu_addr);
                        mm_argtable_set_addr(at, 4, df2_short_logits.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (DF2_SHORTLIST + 63u) >> 6, (hr + 15u) >> 4, 1, 128, 1, 1);
                    });
                    auto t_edges = time_gpu(5, [&]{
                        InkDf2EdgesParams ep{ns, 7u, VOCAB, DF2_SOFTCAP, weights.dflash2.pred_cb.s2[0], weights.dflash2.succ_cb.s2[0], 0u, 0u, {100,101,102,103}};
                        uint64_t pe = mm_push_constants(ctx, &ep, sizeof(ep));
                        mm_enc_set_pipeline(ctx, p_df2_edges_nvfp4);
                        mm_argtable_set_addr(at, 0, df2_uv.gpu_addr); mm_argtable_set_addr(at, 1, df2_ui.gpu_addr);
                        mm_argtable_set_addr(at, 2, df2_sel_h.gpu_addr); mm_argtable_set_addr(at, 3, weights.dflash2.pred_cb.w.gpu_addr);
                        mm_argtable_set_addr(at, 4, weights.dflash2.pred_cb.s.gpu_addr); mm_argtable_set_addr(at, 5, weights.dflash2.succ_cb.w.gpu_addr);
                        mm_argtable_set_addr(at, 6, weights.dflash2.succ_cb.s.gpu_addr); mm_argtable_set_addr(at, 7, df2_edge_probs.gpu_addr);
                        mm_argtable_set_addr(at, 8, df2_edge_logits.gpu_addr); mm_argtable_set_addr(at, 9, pe);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 16, 7, ns, 32, 1, 1);
                    });
                    uint32_t act_s[4] = {0, 1, 2, 3}, anc_t[4] = {100, 101, 102, 103}, anc_p[4] = {64, 64, 64, 64};
                    uint32_t od[MAX_SLOTS][8] = {}; float oc[MAX_SLOTS][8] = {};
                    double t_full = dflash2_propose_batch(act_s, anc_t, anc_p, ns, 7u, od, oc, 1u);
                    printf("  [DF2 ns=%u M=%2u hr=%2u] 10xconvp=%.2f 5Lqkv=%.2f 5Lo=%.2f 5Lgu=%.2f 5Ldn=%.2f head32k=%.2f edges=%.2f | full=%.2f ms\n",
                           ns, M_df, hr, t_convp, t_qkv, t_o, t_gu, t_dn, t_head, t_edges, t_full);
                }
            }
            // X-ray breakdown of DSpark propose (c1 M=8/k=7 AND c4 M=32/k=4) + non-GEMM "other" at B=1/B=8!
            if (weights.dspark.loaded) {
                printf("\n=== X-RAY: DSPARK PROPOSE & NON-GEMM 'OTHER' BREAKDOWN ===\n");
                for (uint32_t ns : {1u, 4u}) {
                    uint32_t M_dsp = ns * DSP_BLOCK;
                    uint32_t m_tiles = (M_dsp + 15u) >> 4;
                    uint32_t head_rows = (ns == 1u) ? 7u : 16u;
                    const auto& dlw = weights.dspark.layers[0];
                    double t_q4_qkv = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                            InkQ4Params qp{M_dsp, 5120u, H, 0}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                            mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_qkv_blk.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_qkv_blk.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_qkv_blk.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, dsp_qkv_raw.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (5120u + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                        }
                    });
                    double t_q4_o = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                            InkQ4Params qp{M_dsp, H, 3072u, 2u}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                            mm_argtable_set_addr(at, 0, dsp_attn_out.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_o_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_o_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_o_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, sk_partial.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 2u, m_tiles, 128, 1, 1);
                            mm_enc_barrier(ctx);
                        }
                    });
                    double t_q4_mlp = time_gpu(5, [&]{
                        for (uint32_t dl = 0; dl < DSP_LAYERS; ++dl) {
                            InkQ4Params qp{M_dsp, DSP_INTER, H, 0}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_bf16_nax);
                            mm_argtable_set_addr(at, 0, dsp_norm.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_gate_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_gate_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_gate_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, dsp_gate.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (DSP_INTER + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                            mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_up_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_up_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_up_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, dsp_up.gpu_addr);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (DSP_INTER + 63u) >> 6, m_tiles, 1, 128, 1, 1);
                            mm_enc_barrier(ctx);
                            InkQ4Params qd{M_dsp, H, DSP_INTER, 4u}; uint64_t pd = mm_push_constants(ctx, &qd, sizeof(qd));
                            mm_enc_set_pipeline(ctx, p_gemm_q4_nax_sk);
                            mm_argtable_set_addr(at, 0, dsp_swiglu.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.layers[dl].q4_down_proj.w.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.dspark.layers[dl].q4_down_proj.s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.layers[dl].q4_down_proj.b.gpu_addr);
                            mm_argtable_set_addr(at, 4, sk_partial.gpu_addr); mm_argtable_set_addr(at, 5, pd);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (H + 31u) >> 5, 4u, m_tiles, 128, 1, 1);
                            mm_enc_barrier(ctx);
                        }
                    });
                    double t_q4_head = time_gpu(5, [&]{
                        InkQ4Params qp{head_rows, VOCAB, H, 0}; uint64_t pq = mm_push_constants(ctx, &qp, sizeof(qp));
                        mm_enc_set_pipeline(ctx, p_gemm_q4_nax);
                        mm_argtable_set_addr(at, 0, dsp_x.gpu_addr); mm_argtable_set_addr(at, 1, weights.dspark.q4_unembed_w.gpu_addr);
                        mm_argtable_set_addr(at, 2, weights.dspark.q4_unembed_s.gpu_addr); mm_argtable_set_addr(at, 3, weights.dspark.q4_unembed_b.gpu_addr);
                        mm_argtable_set_addr(at, 4, dsp_base_logits.gpu_addr); mm_argtable_set_addr(at, 5, pq);
                        mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (VOCAB + 63u) >> 6, (head_rows + 15u) >> 4, 1, 128, 1, 1);
                    });
                    uint32_t act_s[4] = {0, 1, 2, 3}, anc_t[4] = {100, 101, 102, 103}, anc_p[4] = {64, 64, 64, 64};
                    uint32_t od[MAX_SLOTS][8] = {}; float oc[MAX_SLOTS][8] = {};
                    double t_full_prop = dspark_propose_batch(act_s, anc_t, anc_p, ns, (ns == 1u ? 7u : 4u), od, oc);
                    (void)dlw;
                    printf("  [DSpark ns=%u M=%2u hr=%2u] 5L_qkv=%.2f 5L_o=%.2f 5L_mlp=%.2f q4_head=%.2f | full_prop=%.2f ms\n",
                           ns, M_dsp, head_rows, t_q4_qkv, t_q4_o, t_q4_mlp, t_q4_head, t_full_prop);
                }
                // Non-GEMM 48-visit breakdown at B=1 and B=8
                for (uint32_t B : {1u, 8u}) {
                    double t_ar = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            InkARParams arp{B, 3u, B, 1u, H, 99u, 1u, 0u}; uint64_t pa = mm_push_constants(ctx, &arp, sizeof(arp));
                            mm_enc_set_pipeline(ctx, p_attn_res_mix_norm);
                            mm_argtable_set_addr(at, 0, blocks_buf.gpu_addr); mm_argtable_set_addr(at, 1, res_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, weights.layers[VISIT_ORDER[v]].mlp_query.gpu_addr);
                            mm_argtable_set_addr(at, 3, weights.layers[VISIT_ORDER[v]].mlp_norm.gpu_addr);
                            mm_argtable_set_addr(at, 4, weights.layers[VISIT_ORDER[v]].mlp_norm.gpu_addr);
                            mm_argtable_set_addr(at, 5, weights.layers[VISIT_ORDER[v]].mlp_norm.gpu_addr);
                            mm_argtable_set_addr(at, 6, norm_q.gpu_addr); mm_argtable_set_addr(at, 7, norm_k.gpu_addr);
                            mm_argtable_set_addr(at, 8, norm_v.gpu_addr); mm_argtable_set_addr(at, 9, pa);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    double t_conv = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            InkConvParams cp{B, H, H, 0u, 2u, 1u, B, 0u, {}, {}, {}, {}};
                            uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                            mm_enc_set_pipeline(ctx, p_short_conv);
                            mm_argtable_set_addr(at, 0, o_out.gpu_addr); mm_argtable_set_addr(at, 1, weights.layers[VISIT_ORDER[v]].attn_sconv.gpu_addr);
                            mm_argtable_set_addr(at, 2, attn_conv_st[v].gpu_addr); mm_argtable_set_addr(at, 3, h_buf.gpu_addr);
                            mm_argtable_set_addr(at, 4, res_buf.gpu_addr); mm_argtable_set_addr(at, 5, xp_attn[v].gpu_addr);
                            mm_argtable_set_addr(at, 6, pa); mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg(ctx, (H + 63u) / 64u, 1, 1, 64, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    double t_attn = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            const auto& lw = weights.layers[VISIT_ORDER[v]];
                            uint32_t kv_ring = layer_kv_ring(lw.is_global);
                            InkAttnParams ap{B, 6552u, 3456u, 6528u, kv_ring, lw.is_global ? 0u : SWA_WIN, 1u, 0u, 0u, 0u, layer_slot_kv_stride(lw.is_global), {}, {}};
                            uint64_t pa = mm_push_constants(ctx, &ap, sizeof(ap));
                            mm_enc_set_pipeline(ctx, p_attn_decode_gqa3);
                            mm_argtable_set_addr(at, 0, q_buf.gpu_addr); mm_argtable_set_addr(at, 1, r_buf.gpu_addr);
                            mm_argtable_set_addr(at, 2, lw.rel_proj.gpu_addr); mm_argtable_set_addr(at, 3, k_cache[v].gpu_addr);
                            mm_argtable_set_addr(at, 4, v_cache[v].gpu_addr); mm_argtable_set_addr(at, 5, in_proj_out.gpu_addr);
                            mm_argtable_set_addr(at, 6, row_pos_buf.gpu_addr); mm_argtable_set_addr(at, 7, row_slot_buf.gpu_addr);
                            mm_argtable_set_addr(at, 8, attn_out.gpu_addr); mm_argtable_set_addr(at, 9, part_o.gpu_addr);
                            mm_argtable_set_addr(at, 10, part_ml.gpu_addr); mm_argtable_set_addr(at, 11, pa);
                            mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, B * 8u, 1, 1, 96, 1, 1); mm_enc_barrier(ctx);
                        }
                    });
                    double t_rtr = time_gpu(3, [&]{
                        for (uint32_t v = 0; v < 48u; ++v) {
                            if (B == 1u) {
                                InkGemmParams gp{1u, N_EXPERTS, H, 2u}; uint64_t pg = mm_push_constants(ctx, &gp, sizeof(gp));
                                mm_enc_set_pipeline(ctx, p_gemv_bf16_to_f32);
                                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.layers[VISIT_ORDER[v]].router_w.gpu_addr);
                                mm_argtable_set_addr(at, 2, router_logits.gpu_addr); mm_argtable_set_addr(at, 3, pg);
                                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (N_EXPERTS + 7u) >> 3, 1, 1, 64, 1, 1); mm_enc_barrier(ctx);
                            } else {
                                InkGemmParams skp{B, N_EXPERTS, H, 8u}; uint64_t psk = mm_push_constants(ctx, &skp, sizeof(skp));
                                mm_enc_set_pipeline(ctx, p_gemm_bf16_nax_sk);
                                mm_argtable_set_addr(at, 0, norm_q.gpu_addr); mm_argtable_set_addr(at, 1, weights.layers[VISIT_ORDER[v]].router_w.gpu_addr);
                                mm_argtable_set_addr(at, 2, sk_partial.gpu_addr); mm_argtable_set_addr(at, 3, psk);
                                mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, (N_EXPERTS + 31u) >> 5, 8u, 1, 128, 1, 1); mm_enc_barrier(ctx);
                            }
                        }
                    });
                    printf("  [OTHER 48v B=%u] ar48=%.2f (x2=%.2f) conv48=%.2f (x4=%.2f) attn48=%.2f rtr48=%.2f\n",
                           B, t_ar, 2.0 * t_ar, t_conv, 4.0 * t_conv, t_attn, t_rtr);
                }
            }
        }
    }
};

} // namespace ink2
