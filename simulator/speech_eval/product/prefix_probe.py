"""Does a session-start warm-up request make gufo's prompt cache hit on the first user turn?

Observed: the first turn of every new cascade session prefills the whole ~1.16k-token prompt
(gufo log: cache_miss_reason=no_compatible_boundary, common_prefix_tokens=1145) -> ~1.5 s TTFT,
while later turns hit the cache (~0.1-0.4 s). Probe (text-mode prompt + tools, streaming, TTFT
measured client-side), each variant 3x with fresh user questions:
  cold   : system+tools+user (as today)
  warm   : first a max_tokens=1 request with system+tools only, then system+tools+user

    uv run python speech_eval/product/prefix_probe.py --out reports/speech/data/product/prefix_probe.json
"""
import argparse
import asyncio
import json
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from voice_runtime.config import load_config  # noqa: E402
from voice_runtime.tools import McpTools, ToolRegistry, builtin_tools  # noqa: E402

QS = ["What is the capital of Peru?", "How tall is Mount Kilimanjaro?", "Who painted the Mona Lisa?",
      "What is the boiling point of ethanol?", "Name three planets with rings.", "Who wrote Hamlet?"]


async def ttft(llm, cfg, messages, tools, max_tokens=60) -> float:
    t0 = time.perf_counter()
    body = {"model": cfg.llm.model, "messages": messages, "stream": True,
            "max_tokens": max_tokens, "temperature": 0.3}
    if tools:
        body["tools"] = tools
    async with llm.stream("POST", "/chat/completions", json=body) as r:
        async for line in r.aiter_lines():
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                d = json.loads(line[5:])["choices"][0].get("delta", {})
                if d.get("content") or d.get("tool_calls"):
                    t = time.perf_counter() - t0
                    break
        else:
            t = time.perf_counter() - t0
    return round(t, 3)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="speech_eval/product/product.toml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    async with httpx.AsyncClient(base_url=cfg.llm.base_url, timeout=120) as llm:
        reg = ToolRegistry()
        for t in builtin_tools(cfg, llm):
            reg.add(t)
        mcp = McpTools()
        for t in await mcp.start(cfg.mcp_servers):
            reg.add(t)
        tools = reg.schemas()
        sysm = {"role": "system", "content": cfg.text_mode.system_prompt + cfg.text_mode.spoken_suffix}
        res = {"cold": [], "warm": [], "warmup_s": []}
        for i, q in enumerate(QS):
            variant = "cold" if i % 2 == 0 else "warm"
            # unrelated request in between, like another session / the router
            await ttft(llm, cfg, [{"role": "system", "content": "You are terse."},
                                  {"role": "user", "content": f"Say OK {i}."}], None, 4)
            if variant == "warm":
                t0 = time.perf_counter()
                await ttft(llm, cfg, [sysm], tools, 1)
                res["warmup_s"].append(round(time.perf_counter() - t0, 3))
            res[variant].append(await ttft(llm, cfg, [sysm, {"role": "user", "content": q}], tools))
        await mcp.close()
    print(res)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main())
