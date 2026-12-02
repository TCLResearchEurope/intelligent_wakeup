#!/usr/bin/env python3
"""Standard background LLM load for speech measurements (owner: devops). Stdlib only.

Keeps Flash-Next on gufo (:8080) decoding back-to-back: each request is a streamed /v1/completions with
`ignore_eos` and a fixed prompt (prefix-cached after the first request, so the load is ~pure decode);
`--mode mixed` adds an uncached ~2k-token prefill every `--prefill-every` requests (opencode-like).
Per request it writes one JSON line: wall time, TTFT, completion tokens and gufo's own
`completion_tokens_per_second` / `prompt_tokens_per_second`.

    # foreground, 5 min, results to a JSONL + summary on stdout
    scripts/speech/llm_load.py --duration 300 --out reports/speech/data/devops/llm_load_idle.jsonl
    # background load while you measure something (stop it with kill -INT / -TERM; summary on stderr)
    scripts/speech/llm_load.py --out /tmp/load.jsonl & LOAD=$!; sleep 15; <measure>; kill -INT $LOAD; wait $LOAD

Standard settings ("LLM decoding" condition in reports): --mode decode --max-tokens 256, gufo as in the
baseline (HSA_CU_MASK=0:0-23). Give the load ~10 s warm-up before measuring (`--ready-file` is touched
once the first token arrives). Note gufo serves one request at a time: the voice runtime's router queues
behind the load.
"""
from __future__ import annotations

import argparse
import http.client
import json
import signal
import statistics
import sys
import time
from pathlib import Path

PROMPT = (
    "The following is a long, detailed technical report about the history of signal processing, "
    "speech recognition, and speech synthesis, written for engineers. It covers sampling theory, "
    "filter banks, cepstral analysis, hidden Markov models, neural acoustic models, connectionist "
    "temporal classification, transducers, attention-based encoder-decoders, vocoders, neural codecs, "
    "and on-device deployment on CPUs, GPUs and NPUs, with worked examples and practical advice.\n\n"
    "Chapter 1. Sampling and quantization\n\n"
)

# ~2k tokens of varied filler for uncached prefill bursts (mode=mixed); a counter makes each one unique.
FILLER = " ".join(f"Item {i}: the measured value was {i * 37 % 1000} units at step {i}." for i in range(160))

stop = False


def _sig(*_):
    global stop
    stop = True


def one_request(host: str, port: int, model: str, prompt: str, max_tokens: int, cache: bool, timeout: float,
                ready_file: str | None = None) -> dict:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "stream": True, "ignore_eos": True,
            "temperature": 0.7, "seed": 1, "cache_prompt": cache, "stream_options": {"include_usage": True}}
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.time()
    conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    ttft = None
    chunks = 0
    usage = {}
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        try:
            j = json.loads(data)
        except ValueError:
            continue
        if j.get("usage"):
            usage = j["usage"]
        if j.get("choices") and j["choices"][0].get("text"):
            chunks += 1
            if ttft is None:
                ttft = time.time() - t0
                if ready_file:
                    Path(ready_file).touch()
        if stop and chunks:                 # stop promptly; the partial request is still recorded
            break
    conn.close()
    t1 = time.time()
    n = usage.get("completion_tokens", chunks)
    dec = (n - 1) / (t1 - t0 - ttft) if ttft is not None and n > 1 and t1 - t0 > ttft else None
    return {"t_start": round(t0, 3), "t_end": round(t1, 3), "wall_s": round(t1 - t0, 3),
            "ttft_s": round(ttft, 3) if ttft is not None else None, "completion_tokens": n,
            "client_decode_tps": round(dec, 2) if dec else None,
            "server_decode_tps": usage.get("completion_tokens_per_second"),
            "server_prefill_tps": usage.get("prompt_tokens_per_second"),
            "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": usage.get("cached_tokens"),
            "cache": cache, "complete": not stop}


def summarize(rows: list[dict]) -> dict:
    dec = [r for r in rows if r.get("complete") and r.get("cache") and r.get("server_decode_tps")]
    tps = [r["server_decode_tps"] for r in dec]
    ctps = [r["client_decode_tps"] for r in dec if r.get("client_decode_tps")]
    out = {"requests": len(rows), "decode_requests": len(dec), "errors": sum(1 for r in rows if "error" in r)}
    if tps:
        q = statistics.quantiles(tps, n=10) if len(tps) >= 2 else [tps[0]] * 9
        out.update({"server_decode_tps_median": round(statistics.median(tps), 2), "server_decode_tps_p10": round(q[0], 2),
                    "server_decode_tps_p90": round(q[-1], 2), "server_decode_tps_mean": round(statistics.mean(tps), 2)})
    if ctps:
        out["client_decode_tps_median"] = round(statistics.median(ctps), 2)
    tok = sum(r.get("completion_tokens") or 0 for r in rows)
    if rows:
        span = rows[-1]["t_end"] - rows[0]["t_start"]
        out["aggregate_tps"] = round(tok / span, 2) if span > 0 else None
        out["span_s"] = round(span, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default="qwen3.8-flash-next")
    ap.add_argument("--mode", choices=["decode", "mixed"], default="decode")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prefill-every", type=int, default=4, help="mixed mode: uncached prefill every N requests")
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = until SIGINT/SIGTERM")
    ap.add_argument("--requests", type=int, default=0, help="stop after N requests (0 = unlimited)")
    ap.add_argument("--out", help="JSONL per request")
    ap.add_argument("--summary", help="write summary JSON here (also printed to stderr)")
    ap.add_argument("--ready-file", help="touch this file once the first token has arrived")
    ap.add_argument("--tag", default="", help="free-form label stored in every row")
    a = ap.parse_args()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    out = open(a.out, "a") if a.out else None
    rows: list[dict] = []
    t_end = time.time() + a.duration if a.duration > 0 else float("inf")
    i = 0
    while not stop and time.time() < t_end and (a.requests == 0 or i < a.requests):
        burst = a.mode == "mixed" and i % a.prefill_every == a.prefill_every - 1
        prompt = f"[{time.time_ns()}] " + FILLER + "\n\n" + PROMPT if burst else PROMPT
        try:
            r = one_request(a.host, a.port, a.model, prompt, a.max_tokens, not burst, timeout=600, ready_file=a.ready_file)
        except Exception as e:  # keep the load alive; record the error
            r = {"t_start": round(time.time(), 3), "t_end": round(time.time(), 3), "error": str(e)[:300]}
            if not stop:
                time.sleep(2)
        r.update({"i": i, "mode": a.mode, "max_tokens": a.max_tokens, "tag": a.tag})
        rows.append(r)
        if out:
            out.write(json.dumps(r) + "\n"); out.flush()
        i += 1
    s = summarize(rows)
    s.update({"mode": a.mode, "max_tokens": a.max_tokens, "tag": a.tag})
    print(json.dumps(s), file=sys.stderr)
    if a.summary:
        Path(a.summary).write_text(json.dumps(s, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
