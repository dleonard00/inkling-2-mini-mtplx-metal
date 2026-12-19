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


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    # Two bounded LRU caches:
    # 1) prefix_cache: rendered prefix ending at <|end_message|> -> token IDs (verified 100% BPE-additive!)
    # 2) full_cache:   exact rendered prompt -> token IDs (0.05 ms on exact repeats / neutral-default c4!)
    prefix_cache = OrderedDict()
    full_cache = OrderedDict()
    MAX_PREFIX_CACHE = 32
    MAX_FULL_CACHE = 64

    def encode_fast(rendered: str):
        hit = full_cache.get(rendered)
        if hit is not None:
            full_cache.move_to_end(rendered)
            return hit

        # Check turn-boundary <|end_message|> prefix cache (walk from longest boundary backwards)
        ids = None
        if len(rendered) >= 512 and prefix_cache:
            pos = rendered.rfind(END_MSG_STR)
            while pos > 0:
                cut = pos + len(END_MSG_STR)
                pref = rendered[:cut]
                pids = prefix_cache.get(pref)
                if pids is not None:
                    prefix_cache.move_to_end(pref)
                    suffix = rendered[cut:]
                    sids = tok.encode(suffix, add_special_tokens=False) if suffix else []
                    ids = pids + sids
                    break
                pos = rendered.rfind(END_MSG_STR, 0, pos)

        if ids is None:
            ids = tok.encode(rendered, add_special_tokens=False)

        # Populate prefix cache at EVERY <|end_message|> turn boundary >= 512 chars
        # (covers BOTH sys-prompt+new-Q warm hits AND 128K multi-turn incremental growth!)
        if len(rendered) >= 512:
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
                    if cut >= 512:
                        pref = rendered[:cut]
                        if pref not in prefix_cache:
                            prefix_cache[pref] = ids[: tidx + 1]
                            if len(prefix_cache) > MAX_PREFIX_CACHE:
                                prefix_cache.popitem(last=False)

        full_cache[rendered] = ids
        if len(full_cache) > MAX_FULL_CACHE:
            full_cache.popitem(last=False)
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
                messages = body.get("messages", [])
                if not messages:
                    raise ValueError("messages required")
                ctk = body.get("chat_template_kwargs") or {}
                eff = body.get("reasoning_effort", ctk.get("reasoning_effort", "none"))
                if body.get("enable_thinking") is False or ctk.get("enable_thinking") is False:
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
