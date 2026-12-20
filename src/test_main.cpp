#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_top5(const char* label, const ink2::Inkling2Engine& eng, uint32_t row = 0) {
    uint32_t ids[5]; float vals[5];
    eng.get_top5(row, ids, vals);
    printf("[%s] top5:", label);
    for (int i = 0; i < 5; ++i) printf(" (%u, %.4f)", ids[i], vals[i]);
    printf("\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char* home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    const char* env_model = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : std::getenv("INK2_MODEL_DIR");
    std::string model_dir = env_model ? env_model : (std::string(home) + "/models/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality");
    std::string metallib  = "metal/kernels_inkling2.metal";
    bool run_parity = false, run_bench = false, run_bench_t06 = false, run_prefill = false, run_c4 = false, run_profile = false, run_sweep = false, run_c64 = false, run_pf_all = false, run_prof_r10 = false;
    int draft_k = 7;
    int use_q4 = 1;
    int use_q4_layers = 1;
    int max_tokens = 128;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--metallib") && i + 1 < argc) metallib = argv[++i];
        else if (!std::strcmp(argv[i], "--parity")) run_parity = true;
        else if (!std::strcmp(argv[i], "--bench")) run_bench = true;
        else if (!std::strcmp(argv[i], "--bench-t06")) run_bench_t06 = true;
        else if (!std::strcmp(argv[i], "--prefill")) run_prefill = true;
        else if (!std::strcmp(argv[i], "--c4")) run_c4 = true;
        else if (!std::strcmp(argv[i], "--profile")) run_profile = true;
        else if (!std::strcmp(argv[i], "--sweep-k")) run_sweep = true;
        else if (!std::strcmp(argv[i], "--bench-c64")) run_c64 = true;
        else if (!std::strcmp(argv[i], "--bench-pf")) run_pf_all = true;
        else if (!std::strcmp(argv[i], "--profile-r10")) run_prof_r10 = true;
        else if (!std::strcmp(argv[i], "--draft-k") && i + 1 < argc) draft_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bf16-head")) use_q4 = 0;
        else if (!std::strcmp(argv[i], "--bf16-dspark")) use_q4_layers = 0;
        else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    }
    if (!run_parity && !run_bench && !run_bench_t06 && !run_prefill && !run_c4 && !run_profile && !run_sweep && !run_c64 && !run_pf_all && !run_prof_r10) {
        run_parity = true;
        run_bench = true;
    }

    ink2::Inkling2Engine eng;
    if (!eng.init(model_dir, metallib, true)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }
    eng.draft_k = draft_k;
    eng.use_q4_draft_head = (use_q4 != 0);
    eng.use_q4_dspark_layers = (use_q4_layers != 0);

    if (run_profile) {
        eng.profile_breakdown();
    }
    if (run_prof_r10) {
        eng.profile_r10();
    }

    // 1. Exact golden logit parity check vs mtplx 3.1.0 Control 0
    if (run_parity) {
        const uint32_t dbg_ids[27] = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010,
            200000, 200004, 1775, 149884, 220, 68107, 196987, 220, 68169, 30,
            164896, 149899, 150239, 149876, 150107, 13, 200010
        };
        eng.reset_slot(0);
        ink2::LayerDiag diag0{};
        uint32_t t0 = eng.prefill(0, dbg_ids, 27, 0.0f, 1.0f, 0, true, &diag0);
        printf("[parity] visit L2 norms:");
        for (int i = 0; i < 8; ++i) printf(" v%u=%.3f", diag0.layer_ids[i], diag0.l2[i]);
        printf("\n");
        print_top5("parity debug", eng, 0);
        eng.reset_slot(0);
        (void)eng.prefill(0, dbg_ids, 27, 0.0f, 1.0f, 0, true, nullptr);
        print_top5("parity fused", eng, 0);
        printf("[parity] golden top5: (200001, 23.4444) (200006, -6.5683) (123176, -7.4334) (193754, -7.8798) (9850, -8.1158)\n");
        (void)t0;
    }

    // 2. AR vs DSpark greedy parity + golden code_fib match + throughput benchmark
    if (run_bench) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };

        eng.reset_slot(0);
        eng.stats.reset();
        uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, false);
        std::vector<uint32_t> ar_ids = {tok};
        eng.stats.reset();
        auto ta0 = std::chrono::steady_clock::now();
        for (int i = 1; i < max_tokens && tok != 200006; ++i) {
            tok = eng.decode_step_ar(0, tok, 0.0f, 1.0f, 0, false);
            ar_ids.push_back(tok);
        }
        double ar_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
        printf("[AR] %zu tok in %.3fs = %.2f tok/s (%.2f ms/tok)\n",
               ar_ids.size() - 1, ar_s, (ar_ids.size() - 1) / ar_s,
               eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.calls));

        eng.reset_slot(0);
        eng.stats.reset();
        tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
        std::vector<uint32_t> ds_ids = {tok};
        eng.stats.reset();
        auto td0 = std::chrono::steady_clock::now();
        while ((int)ds_ids.size() < max_tokens && tok != 200006) {
            auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
            for (uint32_t t : em) {
                ds_ids.push_back(t);
                tok = t;
                if (t == 200006 || (int)ds_ids.size() >= max_tokens) break;
            }
        }
        double ds_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        size_t cmp_n = std::min(ar_ids.size(), ds_ids.size());
        size_t first_diff = cmp_n;
        for (size_t i = 0; i < cmp_n; ++i) {
            if (ar_ids[i] != ds_ids[i]) { first_diff = i; break; }
        }
        double acc_rate = eng.stats.draft_proposed > 0
            ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        double mean_emit = eng.stats.spec_cycles > 0
            ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
        printf("[DSpark k=%d q4=%d] %zu tok in %.3fs = %.2f tok/s | acc=%.1f%% mean_emit=%.2f | "
               "verify=%.2fms prop=%.2fms obs=%.2fms | AR_match=%zu/%zu\n",
               draft_k, use_q4, ds_ids.size() - 1, ds_s, (ds_ids.size() - 1) / ds_s,
               acc_rate, mean_emit,
               eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_obs_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               first_diff, cmp_n);
        printf("[bench] AR first16:");
        for (size_t i = 0; i < std::min<size_t>(16, ar_ids.size()); ++i) printf(" %u", ar_ids[i]);
        printf("\n");
    }

    if (run_bench_t06) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        constexpr float T = 0.6f, TOP_P = 0.95f;
        constexpr uint64_t SEED = 0xCAFEBABE12345678ull;

        eng.reset_slot(0); eng.set_slot_seed(0, SEED);
        uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, false);
        std::vector<uint32_t> ar_ids = {tok};
        for (int i = 1; i < max_tokens && tok != 200006; ++i) {
            tok = eng.decode_step_ar(0, tok, T, TOP_P, 0, false);
            ar_ids.push_back(tok);
        }

        eng.reset_slot(0); eng.set_slot_seed(0, SEED);
        tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
        std::vector<uint32_t> df_ids = {tok};
        eng.stats.reset();
        auto td0 = std::chrono::steady_clock::now();
        while ((int)df_ids.size() < max_tokens && tok != 200006) {
            auto em = eng.decode_step_dspark(0, tok, T, TOP_P, 0);
            for (uint32_t t : em) {
                df_ids.push_back(t); tok = t;
                if (t == 200006 || (int)df_ids.size() >= max_tokens) break;
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        size_t cmp_n = std::min(ar_ids.size(), df_ids.size());
        size_t fd = cmp_n;
        for (size_t i = 0; i < cmp_n; ++i) if (ar_ids[i] != df_ids[i]) { fd = i; break; }
        double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        double me  = eng.stats.spec_cycles > 0 ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
        printf("[c1 T=0.6 DF2-Tree] %zu tok in %.3fs = %.2f tok/s | acc=%.1f%% mean_emit=%.2f | verify=%.2fms prop=%.2fms | Gumbel_AR_match=%zu/%zu\n",
               df_ids.size() - 1, dt, (df_ids.size() - 1) / dt, acc, me,
               eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles), fd, cmp_n);

        // c4 T=0.6 Gumbel-coupled batch!
        uint32_t toks[4] = {};
        std::vector<uint32_t> c4_seq[4];
        int steps = 128;
        for (uint32_t s = 0; s < 4; ++s) {
            eng.reset_slot(s); eng.set_slot_seed(s, SEED + s * 101ull);
            auto pr = code_prompt; pr[12] += s;
            toks[s] = eng.prefill(s, pr.data(), (uint32_t)pr.size(), 0.0f, 1.0f, 0, true);
            c4_seq[s].push_back(toks[s]);
        }
        eng.stats.reset();
        auto tc0 = std::chrono::steady_clock::now();
        uint32_t em[ink2::Inkling2Engine::MAX_SLOTS][8] = {}, cnt[ink2::Inkling2Engine::MAX_SLOTS] = {};
        while (true) {
            uint32_t act_s[4], act_t[4], n_act = 0;
            float act_tm[4], act_tp[4]; int act_tk[4];
            for (uint32_t s = 0; s < 4; ++s) {
                if ((int)c4_seq[s].size() < steps + 1) {
                    act_s[n_act] = s; act_t[n_act] = toks[s];
                    act_tm[n_act] = T; act_tp[n_act] = TOP_P; act_tk[n_act] = 0;
                    n_act++;
                }
            }
            if (n_act == 0) break;
            eng.decode_step_dspark_batch(act_s, act_t, n_act, act_tm, act_tp, act_tk, em, cnt);
            for (uint32_t r = 0; r < n_act; ++r) {
                uint32_t s = act_s[r];
                for (uint32_t j = 0; j < cnt[r]; ++j) {
                    toks[s] = em[r][j];
                    if ((int)c4_seq[s].size() < steps + 1) c4_seq[s].push_back(toks[s]);
                }
            }
        }
        double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        double c4_acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        printf("[c4 T=0.6 DF2] %d tok in %.3fs = %.2f agg tok/s (%.2f/stream) | acc=%.1f%% | cycles=%llu\n",
               steps * 4, tc, (steps * 4) / tc, steps / tc, c4_acc, (unsigned long long)eng.stats.spec_cycles);
    }

    if (run_prefill) {
        std::vector<uint32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000u + (i * 37u) % 50000u;
        eng.reset_slot(0);
        auto tp0 = std::chrono::steady_clock::now();
        (void)eng.prefill(0, p4k.data(), 4096, 0.0f, 1.0f, 0, true);
        double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        uint32_t p4ids[5]; float p4vals[5]; eng.get_top5(0, p4ids, p4vals);
        printf("[Prefill 4096] %.3fs = %.1f tok/s | top3=(%u,%.2f) (%u,%.2f) (%u,%.2f)\n",
               tp, 4096.0 / tp, p4ids[0], p4vals[0], p4ids[1], p4vals[1], p4ids[2], p4vals[2]);
    }

    if (run_pf_all) {
        for (uint32_t plen : {4096u, 8192u, 16384u}) {
            std::vector<uint32_t> pt(plen);
            for (uint32_t i = 0; i < plen; ++i) pt[i] = 1000u + (i * 37u) % 50000u;
            eng.reset_slot(0);
            auto tp0 = std::chrono::steady_clock::now();
            (void)eng.prefill(0, pt.data(), plen, 0.0f, 1.0f, 0, true);
            double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            uint32_t pids[5]; float pvals[5]; eng.get_top5(0, pids, pvals);
            printf("[Prefill %5u] %.3fs = %7.1f tok/s | top3=(%u,%.2f) (%u,%.2f) (%u,%.2f)\n",
                   plen, tp, (double)plen / tp, pids[0], pvals[0], pids[1], pvals[1], pids[2], pvals[2]);
        }
    }

    if (run_c64) {
        const std::vector<uint32_t> base_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        auto bench_conc = [&](uint32_t nc, float temp, bool use_spec, int steps, std::vector<std::vector<uint32_t>>* out_seqs = nullptr) {
            if (nc > eng.n_slots) return;
            std::vector<uint32_t> sids(nc), toks(nc), lens(nc);
            std::vector<std::vector<uint32_t>> prs(nc), seqs(nc);
            std::vector<const uint32_t*> ptrs(nc);
            std::vector<float> temps(nc, temp), topps(nc, temp > 0.0f ? 0.95f : 1.0f);
            std::vector<int> topks(nc, 0);
            for (uint32_t s = 0; s < nc; ++s) {
                eng.reset_slot(s);
                eng.set_slot_seed(s, 0xCAFEBABE1000ull + s * 101ull);
                prs[s] = base_prompt;
                prs[s][12] += (s % 16u);
                prs[s][14] += (s / 16u) * 7u;
                sids[s] = s;
                ptrs[s] = prs[s].data();
                lens[s] = (uint32_t)prs[s].size();
            }
            eng.prefill_batch(sids.data(), ptrs.data(), lens.data(), nc, temps.data(), topps.data(), topks.data(), use_spec, toks.data());
            for (uint32_t s = 0; s < nc; ++s) seqs[s].push_back(toks[s]);
            std::vector<uint32_t> gen_cnt(nc, 0u);
            eng.stats.reset();
            auto t0 = std::chrono::steady_clock::now();
            uint32_t em[ink2::Inkling2Engine::MAX_SLOTS][8] = {}, cnt[ink2::Inkling2Engine::MAX_SLOTS] = {};
            uint32_t out_ar[ink2::Inkling2Engine::MAX_SLOTS] = {};
            while (true) {
                uint32_t act_s[ink2::Inkling2Engine::MAX_SLOTS], act_t[ink2::Inkling2Engine::MAX_SLOTS], n_act = 0u;
                float act_tm[ink2::Inkling2Engine::MAX_SLOTS], act_tp[ink2::Inkling2Engine::MAX_SLOTS];
                int act_tk[ink2::Inkling2Engine::MAX_SLOTS];
                for (uint32_t s = 0; s < nc; ++s) {
                    if ((int)gen_cnt[s] < steps) {
                        act_s[n_act] = s; act_t[n_act] = toks[s];
                        act_tm[n_act] = temp; act_tp[n_act] = (temp > 0.0f ? 0.95f : 1.0f); act_tk[n_act] = 0;
                        n_act++;
                    }
                }
                if (n_act == 0u) break;
                if (use_spec) {
                    eng.decode_step_dspark_batch(act_s, act_t, n_act, act_tm, act_tp, act_tk, em, cnt);
                    for (uint32_t r = 0; r < n_act; ++r) {
                        uint32_t s = act_s[r];
                        for (uint32_t j = 0; j < cnt[r]; ++j) {
                            toks[s] = em[r][j];
                            if ((int)gen_cnt[s] < steps) { seqs[s].push_back(toks[s]); gen_cnt[s]++; }
                        }
                    }
                } else {
                    eng.decode_step_batch(act_s, act_t, n_act, act_tm, act_tp, act_tk, out_ar);
                    for (uint32_t r = 0; r < n_act; ++r) {
                        uint32_t s = act_s[r];
                        toks[s] = out_ar[r];
                        seqs[s].push_back(toks[s]);
                        gen_cnt[s]++;
                    }
                }
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            uint64_t tot_toks = (uint64_t)nc * (uint64_t)steps;
            double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
            double cyc_ms = eng.stats.spec_cycles > 0 ? (dt * 1000.0 / eng.stats.spec_cycles) : (dt * 1000.0 / std::max(1, steps));
            double ver_ms = eng.stats.spec_cycles > 0 ? (eng.stats.total_ms / eng.stats.spec_cycles) : (eng.stats.total_ms / std::max(1, steps));
            double prp_ms = eng.stats.spec_cycles > 0 ? (eng.stats.dspark_prop_ms / eng.stats.spec_cycles) : 0.0;
            printf("[CLI c%-2u %-3s T=%.1f] %llu tok in %.3fs = %7.1f agg tok/s | acc=%4.1f%% cyc=%5.1fms (ver=%5.1fms prop=%4.1fms cpu=%.1fms) | cyc=%llu\n",
                   nc, use_spec ? "DF2" : "AR", temp, (unsigned long long)tot_toks, dt,
                   (double)tot_toks / dt, acc, cyc_ms, ver_ms, prp_ms, std::max(0.0, cyc_ms - ver_ms - prp_ms),
                   (unsigned long long)eng.stats.spec_cycles);
            if (out_seqs) *out_seqs = std::move(seqs);
        };
        bench_conc(16, 0.0f, true, 64);
        bench_conc(32, 0.0f, true, 64);
        std::vector<std::vector<uint32_t>> seq_df2, seq_ar;
        bench_conc(64, 0.0f, true, 64, &seq_df2);
        bench_conc(64, 0.6f, true, 64);
        bench_conc(64, 0.0f, false, 64, &seq_ar);
        if (seq_df2.size() == 64 && seq_ar.size() == 64) {
            int exact_toks = 0, tot_chk = 0, exact_streams = 0;
            for (uint32_t s = 0; s < 64; ++s) {
                bool ok = (seq_df2[s].size() == seq_ar[s].size());
                size_t n = std::min(seq_df2[s].size(), seq_ar[s].size());
                for (size_t i = 0; i < n; ++i) {
                    tot_chk++;
                    if (seq_df2[s][i] == seq_ar[s][i]) exact_toks++;
                    else ok = false;
                }
                if (ok) exact_streams++;
            }
            printf("[CLI c64 EXACT PARITY] streams=%d/64 tokens=%d/%d\n", exact_streams, exact_toks, tot_chk);
        }
    }

    if (run_c4) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        uint32_t slots[4] = {0, 1, 2, 3};
        uint32_t toks[4] = {};
        float temps[4] = {0, 0, 0, 0}, topp[4] = {1, 1, 1, 1};
        int topk[4] = {0, 0, 0, 0};
        uint32_t out[4];
        std::vector<uint32_t> ar_seq[4];
        for (uint32_t s = 0; s < 4; ++s) {
            eng.reset_slot(s);
            auto pr = code_prompt;
            pr[12] += s; // distinct prompt per stream!
            toks[s] = eng.prefill(s, pr.data(), (uint32_t)pr.size(), 0.0f, 1.0f, 0, false);
            ar_seq[s].push_back(toks[s]);
        }
        auto tc0 = std::chrono::steady_clock::now();
        int steps = 64;
        for (int i = 0; i < steps; ++i) {
            eng.decode_step_batch(slots, toks, 4, temps, topp, topk, out);
            for (uint32_t s = 0; s < 4; ++s) { toks[s] = out[s]; ar_seq[s].push_back(out[s]); }
        }
        double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        printf("[c4 AR]     %d x 4 = %d tok in %.3fs = %.2f agg tok/s (%.2f/stream)\n",
               steps, steps * 4, tc, (steps * 4) / tc, steps / tc);

        // Now Batched c4 DSpark + Multi-Stream Bayes-Optimal R* Pruner + Exact Parity Check!
        std::vector<uint32_t> ds_seq[4];
        for (uint32_t s = 0; s < 4; ++s) {
            eng.reset_slot(s);
            auto pr = code_prompt;
            pr[12] += s;
            toks[s] = eng.prefill(s, pr.data(), (uint32_t)pr.size(), 0.0f, 1.0f, 0, true);
            ds_seq[s].push_back(toks[s]);
        }
        eng.stats.reset();
        auto td0 = std::chrono::steady_clock::now();
        uint32_t em[ink2::Inkling2Engine::MAX_SLOTS][8] = {}, cnt[ink2::Inkling2Engine::MAX_SLOTS] = {};
        while (true) {
            uint32_t act_s[4], act_t[4], n_act = 0;
            float act_tm[4], act_tp[4]; int act_tk[4];
            for (uint32_t s = 0; s < 4; ++s) {
                if ((int)ds_seq[s].size() < steps + 1) {
                    act_s[n_act] = s; act_t[n_act] = toks[s];
                    act_tm[n_act] = 0.0f; act_tp[n_act] = 1.0f; act_tk[n_act] = 0;
                    n_act++;
                }
            }
            if (n_act == 0) break;
            eng.decode_step_dspark_batch(act_s, act_t, n_act, act_tm, act_tp, act_tk, em, cnt);
            for (uint32_t r = 0; r < n_act; ++r) {
                uint32_t s = act_s[r];
                for (uint32_t j = 0; j < cnt[r]; ++j) {
                    toks[s] = em[r][j];
                    if ((int)ds_seq[s].size() < steps + 1) ds_seq[s].push_back(toks[s]);
                }
            }
        }
        double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        int match_tot = 0, cmp_tot = 0;
        for (uint32_t s = 0; s < 4; ++s) {
            size_t m = std::min(ar_seq[s].size(), ds_seq[s].size());
            size_t fd = m;
            for (size_t i = 0; i < m; ++i) { if (ar_seq[s][i] != ds_seq[s][i]) { fd = i; break; } }
            if (fd < m) printf("  [c4 diff] s=%u first_diff=%zu/%zu ar=%u ds=%u\n", s, fd, m, ar_seq[s][fd], ds_seq[s][fd]);
            match_tot += (int)fd; cmp_tot += (int)m;
        }
        double acc_r = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        printf("[c4 DSpark] %d tok in %.3fs = %.2f agg tok/s (%.2f/stream) | acc=%.1f%% | cycles=%llu | parity=%d/%d\n",
               steps * 4, td, (steps * 4) / td, steps / td, acc_r,
               (unsigned long long)eng.stats.spec_cycles, match_tot, cmp_tot);
    }

    if (run_sweep) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        printf("\n=== DSPARK SWEEP (128 tok) ===\n");
        for (int q4l : {1, 0}) {
            eng.use_q4_dspark_layers = (q4l != 0);
            for (int k : {2, 3, 4, 5, 6, 7}) {
                eng.draft_k = k;
                eng.reset_slot(0);
                eng.stats.reset();
                uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
                int n_gen = 1;
                eng.stats.reset();
                auto td0 = std::chrono::steady_clock::now();
                while (n_gen < max_tokens && tok != 200006) {
                    auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
                    for (uint32_t t : em) {
                        n_gen++; tok = t;
                        if (t == 200006 || n_gen >= max_tokens) break;
                    }
                }
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
                double me = eng.stats.spec_cycles > 0 ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
                printf("  [q4L=%d k=%d] %.2f tok/s | acc=%.1f%% emit=%.2f | ver=%.2fms prop=%.2fms obs=%.2fms\n",
                       q4l, k, (n_gen - 1) / dt, acc, me,
                       eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                       eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                       eng.stats.dspark_obs_ms / std::max<uint64_t>(1, eng.stats.spec_cycles));
            }
        }
    }

    return 0;
}
