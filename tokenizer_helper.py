#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for inkling2-mtplx-http.
Called ONCE per HTTP request before prefill (0% CPU & 0 GIL during decode / SSE streaming).
Features:
  - 200x exact <|end_message|> turn-boundary LRU cache (0.055 ms vs 11 ms @ 16K, O(1) @ 128K multi-turn!)
  - Exact full-prompt LRU cache (0.05 ms on repeat / neutral-default c4 requests!)
  - OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages + MTPLX 3.1.0 neutral defaults.
"""
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

END_MSG_STR = "<|end_message|>"


def _canonicalize_messages(messages):
    out = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        nm = dict(m)
        if nm.get("content") is None:
            nm["content"] = ""
        tcs = nm.get("tool_calls")
        if isinstance(tcs, list):
            new_tcs = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                ntc = dict(tc)
                fn = ntc.get("function")
                if isinstance(fn, dict):
                    nfn = dict(fn)
                    args = nfn.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if not s:
                            nfn["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(s)
                                nfn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                nfn["arguments"] = {"raw": args}
                    elif args is None:
                        nfn["arguments"] = {}
                    elif not isinstance(args, dict):
                        nfn["arguments"] = {"value": args}
                    ntc["function"] = nfn
                new_tcs.append(ntc)
            nm["tool_calls"] = new_tcs
        out.append(nm)
    return out


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    # Four bounded LRU caches (2-level turn + \n\n paragraph BPE prefix LRU + exact + LCP):
    # 1) full_cache:   exact rendered prompt -> token IDs (0.05 ms on exact repeats / neutral-default c4!)
    # 2) prefix_cache: Level-1 rendered prefix ending at <|end_message|> -> token IDs (100% BPE-additive!)
    # 3) para_cache:   Level-2 rendered prefix ending at \n\n -> (prefix_ids, anchor_tok_id, anchor_char_start) (1-tok self-verified!)
    # 4) lcp_cache:    recent long prompts (>=2048 chars) with self-verified 1-token overlap LCP reuse (fallback for mid-paragraph tail edits!)
    prefix_cache = OrderedDict()
    para_cache = OrderedDict()
    full_cache = OrderedDict()
    lcp_cache = []  # list of (rendered_str, ids, offsets) max 8 entries
    MAX_PREFIX_CACHE = 32
    MAX_PARA_CACHE = 64
    MAX_FULL_CACHE = 128
    MAX_LCP_CACHE = 8
    MAX_CACHE_CHARS = 512_000      # Cap cached prompt length (~128K tokens) so 262K-1M prompts never bloat 8 workers
    MAX_LCP_CHARS = 262_144        # Avoid allocating 1M-tuple offset_mapping on >64K prompts
    MAX_CACHE_BYTES = 32 * 1024 * 1024  # 32 MiB hard total byte cap per worker across full/prefix/para caches
    cache_bytes = {"full": 0, "prefix": 0, "para": 0}

    def _est_bytes(s: str, ids_list) -> int:
        return len(s) + len(ids_list) * 16

    def _put_bounded(cache: OrderedDict, key: str, val, max_entries: int, bucket: str, nbytes: int):
        if len(key) > MAX_CACHE_CHARS or nbytes > MAX_CACHE_BYTES // 2:
            return
        if key in cache:
            cache.move_to_end(key)
            return
        cache[key] = (val, nbytes)
        cache_bytes[bucket] += nbytes
        while len(cache) > max_entries or (sum(cache_bytes.values()) > MAX_CACHE_BYTES and len(cache) > 1):
            _, (_, eb) = cache.popitem(last=False)
            cache_bytes[bucket] = max(0, cache_bytes[bucket] - eb)

    def _encode_chunked(text: str, chunk_chars: int = 32768):
        n = len(text)
        if n <= chunk_chars:
            return tok.encode(text, add_special_tokens=False)
        ids_out = []
        pos = 0
        while pos < n:
            end = min(n, pos + chunk_chars)
            if end < n:
                cut = -1
                nl = text.rfind("\n", pos + 1024, end)
                while nl > pos + 1024:
                    nxt = text[nl + 1]
                    if not nxt.isspace() and nxt != "<":
                        cut = nl + 1
                        break
                    nl = text.rfind("\n", pos + 1024, nl)
                if cut < 0:
                    sp = text.rfind(" ", pos + 1024, end - 2)
                    while sp > pos + 1024:
                        if not text[sp - 1].isspace() and text[sp + 1].isalnum():
                            cut = sp
                            break
                        sp = text.rfind(" ", pos + 1024, sp)
                if cut < 0:
                    # Never split inside a special token <|...|>
                    lt = text.rfind("<|", max(pos, end - 48), end)
                    gt = text.rfind("|>", max(pos, end - 48), end)
                    if lt > gt and lt > pos:
                        cut = lt
                if cut > pos:
                    end = cut
            ids_out.extend(tok.encode(text[pos:end], add_special_tokens=False))
            pos = end
        return ids_out

    def encode_fast(rendered: str):
        hit = full_cache.get(rendered)
        if hit is not None:
            full_cache.move_to_end(rendered)
            return hit[0]

        # Check turn-boundary <|end_message|> prefix cache (walk from longest boundary backwards)
        ids = None
        if len(rendered) >= 512 and prefix_cache:
            pos = rendered.rfind(END_MSG_STR)
            while pos > 0:
                cut = pos + len(END_MSG_STR)
                if cut <= MAX_CACHE_CHARS:
                    pref = rendered[:cut]
                    pentry = prefix_cache.get(pref)
                    if pentry is not None:
                        prefix_cache.move_to_end(pref)
                        pids = pentry[0]
                        suffix = rendered[cut:]
                        sids = tok.encode(suffix, add_special_tokens=False) if suffix else []
                        ids = pids + sids
                        break
                pos = rendered.rfind(END_MSG_STR, 0, pos)

        # Level-2: \n\n paragraph-boundary BPE prefix LRU (O(1) dict hit with 1-token self-verification!)
        if ids is None and 512 <= len(rendered) <= MAX_CACHE_CHARS + 65536 and para_cache:
            pos = rendered.rfind("\n\n")
            checked = 0
            while pos >= 512 and checked < 16:
                cut = pos + 2
                if cut <= MAX_CACHE_CHARS:
                    pref = rendered[:cut]
                    pentry = para_cache.get(pref)
                    if pentry is not None:
                        para_cache.move_to_end(pref)
                        pids, anchor_id, anchor_c0 = pentry[0]
                        tail_ids = tok.encode(rendered[anchor_c0:], add_special_tokens=False)
                        if tail_ids and tail_ids[0] == anchor_id:
                            ids = pids + tail_ids
                            break
                pos = rendered.rfind("\n\n", 0, pos)
                checked += 1

        # Self-verifying 1-token-overlap LCP prefix cache for long mid-turn / tail-edit prompts (2K..256K chars)
        if ids is None and 2048 <= len(rendered) <= MAX_LCP_CHARS and lcp_cache:
            best_lcp = 0
            best_entry = None
            for prev_str, prev_ids, prev_offs in lcp_cache:
                # Fast coarse 256-char block scan for LCP length
                lim = min(len(rendered), len(prev_str))
                if lim < 1024 or rendered[:256] != prev_str[:256]:
                    continue
                lo, hi = 256, lim
                while lo + 256 <= hi and rendered[lo:lo + 256] == prev_str[lo:lo + 256]:
                    lo += 256
                while lo < hi and rendered[lo] == prev_str[lo]:
                    lo += 1
                if lo > best_lcp:
                    best_lcp = lo
                    best_entry = (prev_str, prev_ids, prev_offs)
            if best_entry is not None and best_lcp >= 1024:
                prev_str, prev_ids, prev_offs = best_entry
                # Binary search largest token index with offset_end <= best_lcp - 16
                target_c = best_lcp - 16
                lo_i, hi_i = 0, len(prev_offs)
                while lo_i < hi_i:
                    mid = (lo_i + hi_i) // 2
                    if prev_offs[mid][1] <= target_c:
                        lo_i = mid + 1
                    else:
                        hi_i = mid
                # Walk back to a clean newline/special-token boundary with 1-token verification anchor
                tidx = lo_i - 1
                while tidx >= 4:
                    c0, c1 = prev_offs[tidx]
                    if c1 > c0 and (prev_str[c1 - 1] == "\n" or prev_ids[tidx] >= 200000):
                        # Re-tokenize from prev_offs[tidx][0] and verify first token matches prev_ids[tidx]!
                        tail_str = rendered[c0:]
                        tail_ids = tok.encode(tail_str, add_special_tokens=False)
                        if tail_ids and tail_ids[0] == prev_ids[tidx]:
                            ids = prev_ids[:tidx] + tail_ids
                        break
                    tidx -= 1

        if ids is None:
            if 1024 <= len(rendered) <= MAX_LCP_CHARS:
                try:
                    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
                    ids = enc["input_ids"]
                    offs = enc["offset_mapping"]
                    if len(ids) == len(offs):
                        if len(rendered) >= 2048:
                            lcp_cache.append((rendered, ids, offs))
                            if len(lcp_cache) > MAX_LCP_CACHE:
                                lcp_cache.pop(0)
                        # Populate Level-2 \n\n paragraph-boundary LRU (last 8 boundaries >= 512 chars)
                        ppos = rendered.rfind("\n\n")
                        p_added = 0
                        while ppos >= 512 and p_added < 8:
                            cut = ppos + 2
                            if cut <= MAX_CACHE_CHARS:
                                pref = rendered[:cut]
                                if pref not in para_cache:
                                    # Binary search token whose end <= cut - 1
                                    lo_i, hi_i = 0, len(offs)
                                    while lo_i < hi_i:
                                        mid = (lo_i + hi_i) // 2
                                        if offs[mid][1] <= cut:
                                            lo_i = mid + 1
                                        else:
                                            hi_i = mid
                                    tidx = lo_i - 1
                                    if tidx >= 4 and offs[tidx][1] == cut and offs[tidx][0] < cut:
                                        pids_slice = ids[:tidx]
                                        _put_bounded(para_cache, pref, (pids_slice, ids[tidx], offs[tidx][0]),
                                                     MAX_PARA_CACHE, "para", _est_bytes(pref, pids_slice))
                            p_added += 1
                            ppos = rendered.rfind("\n\n", 0, ppos)
                except Exception:
                    ids = _encode_chunked(rendered)
            else:
                ids = _encode_chunked(rendered)

        # Populate prefix cache at EVERY <|end_message|> turn boundary in [512 .. MAX_CACHE_CHARS]
        # (covers BOTH sys-prompt+new-Q warm hits AND 128K multi-turn incremental growth without 1M bloat!)
        if 512 <= len(rendered) <= MAX_CACHE_CHARS:
            em_positions = []
            start = 0
            while True:
                p = rendered.find(END_MSG_STR, start)
                if p < 0:
                    break
                em_positions.append(p + len(END_MSG_STR))
                start = p + len(END_MSG_STR)
            tok_em_indices = [i for i, tid in enumerate(ids) if tid == 200010]
            if len(em_positions) == len(tok_em_indices):
                for cut, tidx in zip(em_positions, tok_em_indices):
                    if 512 <= cut <= MAX_CACHE_CHARS:
                        pref = rendered[:cut]
                        if pref not in prefix_cache:
                            pids_slice = ids[: tidx + 1]
                            _put_bounded(prefix_cache, pref, pids_slice,
                                         MAX_PREFIX_CACHE, "prefix", _est_bytes(pref, pids_slice))

        if len(rendered) <= MAX_CACHE_CHARS:
            _put_bounded(full_cache, rendered, ids, MAX_FULL_CACHE, "full", _est_bytes(rendered, ids))
        return ids

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_fast(str(prompt))
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                out = {
                    "ids": ids,
                    "stream": bool(body.get("stream", False)),
                    "include_usage": include_usage,
                    "max_tokens": int(body.get("max_tokens") or 1024),
                    "temperature": float(body.get("temperature", 0.0) or 0.0),
                    "top_p": float(body.get("top_p", 1.0) or 1.0),
                    "top_k": int(body.get("top_k", 0) or 0),
                    "seed": body.get("seed"),
                    "had_seed": (body.get("seed") is not None),
                    "stop": stop,
                    "model": body.get("model") or "",
                }
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                continue

            if endpoint == "anthropic":
                msgs = []
                sys_prompt = body.get("system")
                if isinstance(sys_prompt, str) and sys_prompt:
                    msgs.append({"role": "system", "content": sys_prompt})
                elif isinstance(sys_prompt, list):
                    stxt = "".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                    if stxt:
                        msgs.append({"role": "system", "content": stxt})
                for m in body.get("messages", []):
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "".join(
                            p.get("text", "")
                            for p in c
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                    msgs.append({"role": m.get("role", "user"), "content": c})
                thinking = body.get("thinking")
                eff = "high" if (isinstance(thinking, dict) and thinking.get("type") == "enabled") else "none"
                tools = None
                if body.get("tools"):
                    tools = []
                    for t in body["tools"]:
                        if "function" in t:
                            tools.append(t)
                        else:
                            tools.append({
                                "type": "function",
                                "function": {
                                    "name": t.get("name", ""),
                                    "description": t.get("description", ""),
                                    "parameters": t.get("input_schema", {}),
                                },
                            })
                kwargs = {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": eff}
                if tools:
                    kwargs["tools"] = tools
                rendered = tok.apply_chat_template(msgs, **kwargs)
                ids = encode_fast(rendered)
                stop = body.get("stop_sequences") or []
                if isinstance(stop, str):
                    stop = [stop]
            else:
                messages = _canonicalize_messages(body.get("messages", []))
                if not messages:
                    raise ValueError("messages required")
                ctk = body.get("chat_template_kwargs") or {}
                eff = body.get("reasoning_effort", ctk.get("reasoning_effort", "none"))
                if body.get("enable_thinking") is False or ctk.get("enable_thinking") is False:
                    eff = "none"
                elif isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled":
                    eff = "none"
                elif (body.get("enable_thinking") is True or ctk.get("enable_thinking") is True) and eff == "none":
                    eff = "medium"
                kwargs = {"tokenize": False, "add_generation_prompt": True}
                if eff is not None:
                    kwargs["reasoning_effort"] = eff
                tools = body.get("tools")
                if tools:
                    kwargs["tools"] = tools
                rendered = tok.apply_chat_template(messages, **kwargs)
                ids = encode_fast(rendered)
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]

            out = {
                "ids": ids,
                "stream": bool(body.get("stream", False)),
                "include_usage": include_usage,
                "max_tokens": int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024),
                "temperature": float(body.get("temperature", 0.0) or 0.0),
                "top_p": float(body.get("top_p", 1.0) or 1.0),
                "top_k": int(body.get("top_k", 0) or 0),
                "seed": body.get("seed"),
                "had_seed": (body.get("seed") is not None),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
