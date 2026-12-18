#!/usr/bin/env python3
"""Full live HTTP Qualification Gate + MTPLX 3.1.0 Neutral-Default Test + 128K Multi-Turn Benchmark
for Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality (port 8120)."""
import argparse
import asyncio
import json
import os
import socket
import statistics
import subprocess
import time
import httpx

PROMPTS_C1 = [
    ("code_fib", "Write a clean, well-documented Python function that computes the n-th Fibonacci number using fast doubling in O(log n) time, and briefly explain why it works."),
    ("math_dp", "Solve the 0/1 knapsack dynamic programming problem step by step for items (w=2,v=6),(w=2,v=10),(w=3,v=12) with capacity 5, showing the DP table."),
    ("prose_sys", "Explain how modern operating systems implement virtual memory, page tables, TLBs, and copy-on-write fork in three concise paragraphs."),
    ("logic_grid", "Three friends Alice, Bob, and Carol each own a different pet (cat, dog, parrot) and live in red, blue, or green houses. Alice does not live in the red house. The dog owner lives in the blue house. Carol owns the parrot. Bob does not live in the green house. Who owns which pet and lives in which house? Give the final answer clearly."),
    ("json_api", "Write a valid JSON OpenAPI 3.0 snippet for a POST /v1/orders endpoint accepting item_id, quantity, and customer_email with HTTP 201 and 400 responses."),
    ("sql_opt", "Given a PostgreSQL table events(id bigint, user_id int, created_at timestamptz, payload jsonb) with 500M rows, explain how to optimize a query filtering by user_id and the last 7 days of created_at, including exact CREATE INDEX statements."),
]


def get_rss_gib(port: int) -> float:
    try:
        pids = subprocess.check_output(["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], text=True).strip().splitlines()
        if not pids:
            return 0.0
        kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", pids[0]], text=True).strip())
        return kb / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def get_swap_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
        part = out.split("used =")[1].strip().split()[0]
        if part.endswith("M"):
            return float(part[:-1])
        if part.endswith("G"):
            return float(part[:-1]) * 1024.0
        return float(part)
    except Exception:
        return 0.0


async def stream_chat(client: httpx.AsyncClient, url: str, model: str, messages, max_tokens=256,
                      temperature=0.0, enable_thinking=False, seed=42, extra_fields=None, timeout=300.0):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        payload["reasoning_effort"] = "medium"
    if extra_fields:
        payload.update(extra_fields)

    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    content_parts = []
    reason_parts = []
    usage = {}
    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload, timeout=timeout) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            c = delta.get("content") or ""
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c or rc:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
                if c:
                    content_parts.append(c)
                if rc:
                    reason_parts.append(rc)
    wall = time.perf_counter() - t0
    ttft = ttft if ttft is not None else wall
    comp_toks = int(usage.get("completion_tokens") or chunks)
    ptoks = int(usage.get("prompt_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    dec_s = max(wall - ttft, 1e-4)
    dec_tps = max(comp_toks - 1, 1) / dec_s if comp_toks > 1 else comp_toks / max(wall, 1e-4)
    return {
        "toks": comp_toks,
        "ptoks": ptoks,
        "cached": cached,
        "ttft_s": ttft,
        "wall_s": wall,
        "dec_tps": dec_tps,
        "e2e_tps": comp_toks / max(wall, 1e-4),
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
    }


def make_haystack(target_chars: int, depth_pct: int, code: str, offset: int = 0):
    filler = (
        "Archive log entry: distributed telemetry sensor array recorded nominal thermal, acoustic, and barometric "
        "readings across redundant storage sectors with checksum verification passed and zero packet loss.\n"
    )
    n_lines = max(20, target_chars // len(filler))
    pos = max(1, min(n_lines - 2, int(n_lines * depth_pct / 100)))
    lines = []
    for i in range(n_lines):
        if i == pos:
            lines.append(f"CRITICAL ARCHIVE RECORD: The Sector 9 authorization code is {code}. Remember this exact code.\n")
        else:
            lines.append(f"[{offset + i:06d}] {filler}")
    return "".join(lines)


async def run_128k_multiturn(args):
    url = f"http://127.0.0.1:{args.port}"
    swap_start = get_swap_mb()
    cold_start_s = 0.0
    if not args.no_start:
        subprocess.run(["./start.sh", "stop", "--port", str(args.port)], check=False)
        time.sleep(2.0)
        t0 = time.perf_counter()
        subprocess.run(["./start.sh", "start", "--port", str(args.port), "--max-ctx", "131072"], check=True)
        cold_start_s = time.perf_counter() - t0
    rss_start = get_rss_gib(args.port)

    async with httpx.AsyncClient() as cl:
        h = (await cl.get(f"{url}/health", timeout=10.0)).json()
        model = args.model or h.get("model") or "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"
        print(f"[128K] Start={cold_start_s:.2f}s | max_ctx={h.get('max_ctx')} | drafter={h.get('drafter')} | RSS={rss_start:.2f} GiB | swap={swap_start:.1f} MB", flush=True)

        # 5-turn growing multi-turn conversation reaching ~125K-128K context!
        # ~130K chars per ~25K-token turn (~5.2 chars/tok on archive log lines)
        messages = [{"role": "system", "content": "You are a precise telemetry archive assistant. Track every Sector 9 authorization code across all turns. Be concise."}]
        turns_spec = [
            ("T1_25K", 130000, 30, "ORBIT-1104-ALPHA", "State ONLY the Batch 1 Sector 9 authorization code."),
            ("T2_50K", 130000, 50, "PULSAR-2209-BETA", "State ONLY the Batch 2 Sector 9 authorization code."),
            ("T3_75K", 130000, 50, "QUASAR-3317-GAMMA", "State ONLY the Batch 3 Sector 9 authorization code."),
            ("T4_100K", 130000, 50, "NEBULA-4428-DELTA", "State ONLY the Batch 4 Sector 9 authorization code."),
            ("T5_125K", 130000, 70, "ZENITH-5539-OMEGA", "List ALL FIVE Sector 9 authorization codes from Batches 1 through 5 (one per line)."),
        ]
        turn_results = []
        total_wall_t0 = time.perf_counter()
        peak_rss = rss_start
        for idx, (tname, chars, depth, code, ask) in enumerate(turns_spec):
            chunk = f"=== ARCHIVE BATCH {idx + 1} ===\n" + make_haystack(chars, depth, code, offset=idx * 10000) + f"\n{ask}"
            messages.append({"role": "user", "content": chunk})
            res = await stream_chat(cl, url, model, messages, max_tokens=384, temperature=0.0, enable_thinking=False, timeout=600.0)
            reply_txt = res["content"].strip() or res["reasoning"].strip()
            messages.append({"role": "assistant", "content": res["content"].strip() or f"Batch {idx + 1} code: {code}"})
            cur_rss = get_rss_gib(args.port)
            peak_rss = max(peak_rss, cur_rss)
            new_toks = max(res["ptoks"] - res["cached"], 1)
            eff_pf_tps = new_toks / max(res["ttft_s"], 1e-4)
            recall_ok = code in (res["content"] + res["reasoning"])
            if idx == 4:
                all5 = all(c in (res["content"] + res["reasoning"]) for c in
                           ["ORBIT-1104-ALPHA", "PULSAR-2209-BETA", "QUASAR-3317-GAMMA", "NEBULA-4428-DELTA", "ZENITH-5539-OMEGA"])
            else:
                all5 = None
            tr = {
                "turn": tname,
                "ptoks": res["ptoks"],
                "cached": res["cached"],
                "new_prefill_toks": new_toks,
                "ttft_s": round(res["ttft_s"], 3),
                "new_prefill_tps": round(eff_pf_tps, 1),
                "dec_tps": round(res["dec_tps"], 2),
                "comp_toks": res["toks"],
                "wall_s": round(res["wall_s"], 3),
                "rss_gib": round(cur_rss, 2),
                "recall_pass": recall_ok,
                "all5_recall_pass": all5,
                "preview": reply_txt[:140],
            }
            turn_results.append(tr)
            print(f"  {tname:8s}: ctx={res['ptoks']:6d} (cached={res['cached']:6d}, new={new_toks:5d}) | "
                  f"ttft={res['ttft_s']:5.2f}s ({eff_pf_tps:6.1f} pf tok/s) | dec={res['dec_tps']:6.2f} tok/s | "
                  f"wall={res['wall_s']:5.2f}s | RSS={cur_rss:.2f} GiB | recall={recall_ok}"
                  + (f" all5={all5}" if all5 is not None else ""), flush=True)

        total_wall_s = time.perf_counter() - total_wall_t0
        swap_delta = max(0.0, round(get_swap_mb() - swap_start, 1))
        all_recall = all(t["recall_pass"] for t in turn_results) and bool(turn_results[-1]["all5_recall_pass"])
        res_128k = {
            "max_ctx": h.get("max_ctx"),
            "drafter": h.get("drafter"),
            "cold_start_s": round(cold_start_s, 2),
            "peak_ctx_toks": turn_results[-1]["ptoks"],
            "total_wall_s": round(total_wall_s, 2),
            "peak_rss_gib": round(peak_rss, 2),
            "swap_delta_mb": swap_delta,
            "all_recall_pass": all_recall,
            "turns": turn_results,
        }
        print(f"=== 128K MULTI-TURN DONE: peak_ctx={res_128k['peak_ctx_toks']} tok | total_wall={total_wall_s:.2f}s | "
              f"peak_RSS={peak_rss:.2f} GiB | swap_delta={swap_delta:.1f} MB | all_recall={all_recall} ===", flush=True)
        with open(args.out, "w") as f:
            json.dump(res_128k, f, indent=2)


async def run_all(args):
    if args.bench_128k:
        await run_128k_multiturn(args)
        return

    url = f"http://127.0.0.1:{args.port}"
    swap_start = get_swap_mb()
    cold_start_s = 0.0
    if not args.no_start:
        subprocess.run(["./start.sh", "stop", "--port", str(args.port)], check=False)
        time.sleep(2.0)
        t0 = time.perf_counter()
        subprocess.run(["./start.sh", "start", "--port", str(args.port)], check=True)
        cold_start_s = time.perf_counter() - t0
    rss_start = get_rss_gib(args.port)

    async with httpx.AsyncClient() as cl:
        h = (await cl.get(f"{url}/health", timeout=10.0)).json()
        ms = (await cl.get(f"{url}/v1/models", timeout=10.0)).json()
        model_ids = [m["id"] for m in ms.get("data", [])]
        model = args.model or (model_ids[0] if model_ids else "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality")
        print(f"[1/9] Cold start: {cold_start_s:.2f}s | drafter={h.get('drafter')} | max_ctx={h.get('max_ctx')} | RSS={rss_start:.2f} GiB | swap={swap_start:.1f} MB", flush=True)

        # Warmup
        await stream_chat(cl, url, model, [{"role": "user", "content": "What is 6 * 7? Reply with just the number."}], max_tokens=16, temperature=0.0)

        # [2/9] c1 T=0.0
        print("[2/9] c1 T=0.0 (6 standard prompts, 256 tok)...", flush=True)
        c1_t0 = {}
        c1_t0_full = {}
        c1_t0_speeds = []
        for name, p in PROMPTS_C1:
            res = await stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0)
            c1_t0[name] = {"dec": round(res["dec_tps"], 2), "e2e": round(res["e2e_tps"], 2), "ttft_ms": round(res["ttft_s"]*1e3, 1), "toks": res["toks"], "preview": (res["content"] or res["reasoning"])[:100]}
            c1_t0_full[name] = (res["reasoning"] + "\n" + res["content"]).strip()
            c1_t0_speeds.append(res["dec_tps"])
            print(f"      {name:10s}: dec={res['dec_tps']:6.2f} tok/s  e2e={res['e2e_tps']:6.2f}  ttft={res['ttft_s']*1e3:5.1f}ms  toks={res['toks']:3d}", flush=True)
        c1_t0_med = statistics.median(c1_t0_speeds)
        c1_t0_max = max(c1_t0_speeds)
        print(f"      => MEDIAN c1 T=0.0: {c1_t0_med:.2f} tok/s (peak {c1_t0_max:.2f})", flush=True)

        # [3/9] c1 T=0.6
        print("[3/9] c1 T=0.6 (6 standard prompts, 256 tok)...", flush=True)
        c1_t06 = {}
        c1_t06_speeds = []
        for name, p in PROMPTS_C1:
            res = await stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6, extra_fields={"top_p": 0.95})
            c1_t06[name] = {"dec": round(res["dec_tps"], 2), "toks": res["toks"]}
            c1_t06_speeds.append(res["dec_tps"])
            print(f"      {name:10s}: dec={res['dec_tps']:6.2f} tok/s  toks={res['toks']:3d}", flush=True)
        c1_t06_med = statistics.median(c1_t06_speeds)
        c1_t06_max = max(c1_t06_speeds)
        print(f"      => MEDIAN c1 T=0.6: {c1_t06_med:.2f} tok/s (peak {c1_t06_max:.2f})", flush=True)

        # [4/9] c4 Concurrent T=0.0 & T=0.6 + c1==c4 parity
        print("[4/9] c4 Concurrent (T=0.0 & T=0.6, 4 simultaneous streams x 256 tok)...", flush=True)
        c4_keys = [PROMPTS_C1[0][0], PROMPTS_C1[1][0], PROMPTS_C1[2][0], PROMPTS_C1[4][0]]
        c4_prompts = [PROMPTS_C1[0][1], PROMPTS_C1[1][1], PROMPTS_C1[2][1], PROMPTS_C1[4][1]]
        t0 = time.perf_counter()
        res_c4_0 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0) for p in c4_prompts])
        w4_0 = time.perf_counter() - t0
        c4_t0_tot = sum(x["toks"] for x in res_c4_0)
        c4_t0_sum_dec = sum(x["dec_tps"] for x in res_c4_0)
        c4_t0_agg = c4_t0_tot / max(w4_0, 1e-4)
        c4_t0_max_ttft = max(x["ttft_s"] for x in res_c4_0) * 1e3
        c1_c4_matches = []
        for k, r4 in zip(c4_keys, res_c4_0):
            s1 = c1_t0_full[k]
            s4 = (r4["reasoning"] + "\n" + r4["content"]).strip()
            mlen = min(len(s1), len(s4))
            pref = 0
            while pref < mlen and s1[pref] == s4[pref]:
                pref += 1
            c1_c4_matches.append({"prompt": k, "exact": (s1 == s4), "prefix_chars": pref, "total_chars": mlen})
        c1_c4_exact = sum(1 for m in c1_c4_matches if m["exact"])
        print(f"      c4 T=0.0: agg_e2e={c4_t0_agg:.2f} tok/s | sum_dec={c4_t0_sum_dec:.2f} tok/s | max_ttft={c4_t0_max_ttft:.1f}ms | toks={c4_t0_tot} wall={w4_0:.2f}s | c1==c4_exact={c1_c4_exact}/4", flush=True)

        t0 = time.perf_counter()
        res_c4_6 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6, extra_fields={"top_p": 0.95}) for p in c4_prompts])
        w4_6 = time.perf_counter() - t0
        c4_t06_tot = sum(x["toks"] for x in res_c4_6)
        c4_t06_sum_dec = sum(x["dec_tps"] for x in res_c4_6)
        c4_t06_agg = c4_t06_tot / max(w4_6, 1e-4)
        c4_t06_max_ttft = max(x["ttft_s"] for x in res_c4_6) * 1e3
        print(f"      c4 T=0.6: agg_e2e={c4_t06_agg:.2f} tok/s | sum_dec={c4_t06_sum_dec:.2f} tok/s | max_ttft={c4_t06_max_ttft:.1f}ms | toks={c4_t06_tot} wall={w4_6:.2f}s", flush=True)

        # [5/9] MTPLX 3.1.0 Neutral-Default 4-Client Concurrent Fast-Path Test
        print("[5/9] MTPLX 3.1.0 Neutral-Default 4-Client Concurrent Test (explicit min_p=0, rep_pen=1, logit_bias={})...", flush=True)
        neutral_extras = {"top_p": 0.95, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "logit_bias": {}}
        t0 = time.perf_counter()
        res_nd_0 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0, extra_fields=neutral_extras) for p in c4_prompts])
        wnd_0 = time.perf_counter() - t0
        nd0_tot = sum(x["toks"] for x in res_nd_0)
        nd0_agg = nd0_tot / max(wnd_0, 1e-4)
        nd0_max_ttft = max(x["ttft_s"] for x in res_nd_0) * 1e3

        t0 = time.perf_counter()
        res_nd_6 = await asyncio.gather(*[stream_chat(cl, url, model, [{"role": "user", "content": p}], max_tokens=256, temperature=0.6, extra_fields=neutral_extras) for p in c4_prompts])
        wnd_6 = time.perf_counter() - t0
        nd6_tot = sum(x["toks"] for x in res_nd_6)
        nd6_agg = nd6_tot / max(wnd_6, 1e-4)
        nd6_max_ttft = max(x["ttft_s"] for x in res_nd_6) * 1e3
        nd_pass = (nd0_max_ttft < 500.0 and nd6_max_ttft < 500.0 and nd0_agg >= 0.90 * c4_t0_agg)
        print(f"      Neutral c4 T=0.0: agg={nd0_agg:.2f} tok/s (max_ttft={nd0_max_ttft:.1f}ms) | T=0.6: agg={nd6_agg:.2f} tok/s (max_ttft={nd6_max_ttft:.1f}ms) | pass={nd_pass}", flush=True)

        # [6/9] 4K Cold + Needle + 4K Warm Prefix Cache
        print("[6/9] 4K Cold Prefill + Needle & 4K Warm Prefix Cache...", flush=True)
        sys4 = "You are a precise assistant. Answer using only the archive below.\n\n" + make_haystack(21500, 50, "ZIRCON-8842-NOVA")
        r4c = await stream_chat(cl, url, model, [{"role": "system", "content": sys4}, {"role": "user", "content": "What is the Sector 9 authorization code? Reply with ONLY the code."}], max_tokens=192, temperature=0.0)
        n4_pass = "ZIRCON-8842-NOVA" in (r4c["content"] + r4c["reasoning"])
        pf4_tps = (r4c["ptoks"] or 4096) / max(r4c["ttft_s"], 1e-4)
        print(f"      4K Cold : {pf4_tps:.1f} tok/s (ttft={r4c['ttft_s']:.3f}s, ptoks={r4c['ptoks']}) needle={n4_pass} got={r4c['content'].strip()!r}", flush=True)
        r4w = await stream_chat(cl, url, model, [{"role": "system", "content": sys4}, {"role": "user", "content": "Repeat the exact Sector 9 code from the archive."}], max_tokens=192, temperature=0.0)
        n4w_pass = "ZIRCON-8842-NOVA" in (r4w["content"] + r4w["reasoning"])
        print(f"      4K Warm (sys+new Q): ttft={r4w['ttft_s']*1e3:.1f}ms cached={r4w['cached']}/{r4w['ptoks']} pass={n4w_pass}", flush=True)

        # [7/9] 16K Cold + 3/3 16K Needle + 16K Warm Prefix Cache
        print("[7/9] 16K Cold Prefill + 3/3 16K Needle (10%, 50%, 90%) + 16K Warm...", flush=True)
        needles_16k = []
        last_sys16 = None
        for depth, code in [(10, "COBALT-4193-APEX"), (50, "QUARTZ-7721-LYRA"), (90, "AMBER-5508-ORION")]:
            sys16 = "You are a precise assistant. Answer using only the archive below.\n\n" + make_haystack(84000, depth, code)
            last_sys16 = sys16
            r16 = await stream_chat(cl, url, model, [{"role": "system", "content": sys16}, {"role": "user", "content": "What is the Sector 9 authorization code? Reply with ONLY the code."}], max_tokens=192, temperature=0.0)
            ok = code in (r16["content"] + r16["reasoning"])
            tps16 = (r16["ptoks"] or 16200) / max(r16["ttft_s"], 1e-4)
            needles_16k.append({"depth": depth, "code": code, "pass": ok, "ptoks": r16["ptoks"], "ttft_s": round(r16["ttft_s"], 3), "toks_s": round(tps16, 1), "got": r16["content"].strip()[:80]})
            print(f"      16K Needle @{depth}%: {tps16:.1f} tok/s (ttft={r16['ttft_s']:.3f}s, ptoks={r16['ptoks']}) pass={ok} got={r16['content'].strip()[:40]!r}", flush=True)
        r16w = await stream_chat(cl, url, model, [{"role": "system", "content": last_sys16}, {"role": "user", "content": "State the Sector 9 code only."}], max_tokens=192, temperature=0.0)
        n16w_pass = "AMBER-5508-ORION" in (r16w["content"] + r16w["reasoning"])
        print(f"      16K Warm (sys+new Q): ttft={r16w['ttft_s']*1e3:.1f}ms cached={r16w['cached']}/{r16w['ptoks']} pass={n16w_pass}", flush=True)

        # [8/9] Thinking Mode
        print("[8/9] Thinking Mode...", flush=True)
        rth = await stream_chat(cl, url, model, [{"role": "user", "content": "Compute 17 * 23 + 9 carefully and show the final answer."}], max_tokens=256, temperature=0.0, enable_thinking=True)
        th_pass = "400" in (rth["content"] + rth["reasoning"])
        print(f"      Thinking: dec={rth['dec_tps']:.2f} tok/s | toks={rth['toks']} think_chars={len(rth['reasoning'])} content_chars={len(rth['content'])} pass={th_pass}", flush=True)

        # [9/9] Anthropic /v1/messages (non-stream + stream)
        print("[9/9] Anthropic /v1/messages (non-stream & stream)...", flush=True)
        ant_ns_pass = False
        ant_st_pass = False
        try:
            r_ns = await cl.post(f"{url}/v1/messages", json={
                "model": model, "max_tokens": 128, "temperature": 0.0,
                "messages": [{"role": "user", "content": "What is 29 * 31? Reply briefly."}]
            }, timeout=60.0)
            if r_ns.status_code == 200:
                d = r_ns.json()
                txt = " ".join(b.get("text", "") + b.get("thinking", "") for b in d.get("content", []))
                ant_ns_pass = "899" in txt
                print(f"      Anthropic non-stream: status=200 pass={ant_ns_pass} text={txt[:80]!r}", flush=True)
            else:
                print(f"      Anthropic non-stream: status={r_ns.status_code} body={r_ns.text[:120]}", flush=True)
        except Exception as e:
            print(f"      Anthropic non-stream ERROR: {e}", flush=True)

        try:
            ev = 0
            st_txt = []
            async with cl.stream("POST", f"{url}/v1/messages", json={
                "model": model, "max_tokens": 64, "temperature": 0.0, "stream": True,
                "messages": [{"role": "user", "content": "Say hello in five words."}]
            }, timeout=60.0) as r_st:
                if r_st.status_code == 200:
                    async for line in r_st.aiter_lines():
                        if line.startswith("event:"):
                            ev += 1
                        elif line.startswith("data: "):
                            try:
                                obj = json.loads(line[6:])
                                delta = obj.get("delta") or {}
                                if delta.get("text"):
                                    st_txt.append(delta["text"])
                                elif delta.get("thinking"):
                                    st_txt.append(delta["thinking"])
                            except Exception:
                                pass
                    ant_st_pass = ev >= 4 and len("".join(st_txt).strip()) > 0
                    print(f"      Anthropic stream    : status=200 events={ev} pass={ant_st_pass} text={''.join(st_txt)[:60]!r}", flush=True)
                else:
                    print(f"      Anthropic stream    : status={r_st.status_code}", flush=True)
        except Exception as e:
            print(f"      Anthropic stream ERROR: {e}", flush=True)

        h_end = (await cl.get(f"{url}/health", timeout=10.0)).json()

    rss_end = get_rss_gib(args.port)
    swap_delta = max(0.0, round(get_swap_mb() - swap_start, 1))
    n16_ok = sum(1 for x in needles_16k if x["pass"])
    all_pass = bool(n4_pass and n4w_pass and n16_ok == 3 and n16w_pass and th_pass and ant_ns_pass and ant_st_pass and nd_pass and swap_delta == 0.0)

    out = {
        "host": socket.gethostname(),
        "engine": args.label,
        "model": model,
        "drafter": h.get("drafter"),
        "max_ctx": h.get("max_ctx"),
        "port": args.port,
        "all_pass": all_pass,
        "cold_start_s": round(cold_start_s, 2),
        "rss_start_gib": round(rss_start, 2),
        "rss_end_gib": round(rss_end, 2),
        "swap_delta_mb": swap_delta,
        "c1_t0_med": round(c1_t0_med, 2),
        "c1_t0_max": round(c1_t0_max, 2),
        "c1_t0": c1_t0,
        "c1_t06_med": round(c1_t06_med, 2),
        "c1_t06_max": round(c1_t06_max, 2),
        "c1_t06": c1_t06,
        "c4_t0": {"agg_e2e": round(c4_t0_agg, 2), "sum_dec": round(c4_t0_sum_dec, 2), "max_ttft_ms": round(c4_t0_max_ttft, 1), "toks": c4_t0_tot, "wall_s": round(w4_0, 2), "c1_c4_exact": f"{c1_c4_exact}/4", "c1_c4_details": c1_c4_matches},
        "c4_t06": {"agg_e2e": round(c4_t06_agg, 2), "sum_dec": round(c4_t06_sum_dec, 2), "max_ttft_ms": round(c4_t06_max_ttft, 1), "toks": c4_t06_tot, "wall_s": round(w4_6, 2)},
        "neutral_default_c4": {"t0_agg": round(nd0_agg, 2), "t0_max_ttft_ms": round(nd0_max_ttft, 1), "t06_agg": round(nd6_agg, 2), "t06_max_ttft_ms": round(nd6_max_ttft, 1), "pass": nd_pass},
        "pf_4k_cold": {"toks_s": round(pf4_tps, 1), "ttft_s": round(r4c["ttft_s"], 3), "ptoks": r4c["ptoks"], "needle_pass": n4_pass},
        "pf_4k_warm": {"ttft_ms": round(r4w["ttft_s"]*1e3, 1), "cached": f"{r4w['cached']}/{r4w['ptoks']}", "pass": n4w_pass},
        "pf_16k_cold_med": round(statistics.median([x["toks_s"] for x in needles_16k]), 1),
        "pf_16k_needles": needles_16k,
        "needle_16k_pass": f"{n16_ok}/3",
        "pf_16k_warm": {"ttft_ms": round(r16w["ttft_s"]*1e3, 1), "cached": f"{r16w['cached']}/{r16w['ptoks']}", "pass": n16w_pass},
        "thinking": {"dec": round(rth["dec_tps"], 2), "toks": rth["toks"], "think_chars": len(rth["reasoning"]), "content_chars": len(rth["content"]), "pass": th_pass},
        "anthropic": {"non_stream_pass": ant_ns_pass, "stream_pass": ant_st_pass},
        "engine_stats": h_end.get("stats", {}),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"=== FINAL: RSS={rss_start:.2f}->{rss_end:.2f} GiB | swap_delta={swap_delta:.1f} MB | ALL_PASS={all_pass} ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8120)
    ap.add_argument("--model", default="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality")
    ap.add_argument("--label", default="inkling2-mini-mtplx-metal-dflash2")
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--bench-128k", action="store_true")
    ap.add_argument("--out", default="qual_result.json")
    asyncio.run(run_all(ap.parse_args()))
