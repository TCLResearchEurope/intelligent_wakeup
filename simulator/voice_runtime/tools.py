"""Tools the router can call: built-ins, other models (expert LLM, video), and MCP servers.

A tool returns text that is injected into the duplex model as a [Tool result]. Long-running
tools (video) return an "accepted" result immediately and call `notify` later with the final
result, which is injected as a second [Tool result].
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Config, McpServerConfig

log = logging.getLogger(__name__)

Notify = Callable[[str, str], None]             # (tool_name, result_text) -> inject later
ToolFn = Callable[[dict[str, Any], Notify], Awaitable[str]]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: ToolFn
    heavy: bool = False   # uses the GPU-heavy back-end; serialized by the router

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def add(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


# ---------------------------------------------------------------- built-ins

async def _get_time(args: dict[str, Any], notify: Notify) -> str:
    now = dt.datetime.now().astimezone()
    return now.strftime("%A, %d %B %Y, %H:%M %Z")


_WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
        48: "rime fog", 51: "light drizzle", 53: "drizzle", 55: "dense drizzle",
        61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
        71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
        81: "rain showers", 82: "violent rain showers", 85: "snow showers", 86: "snow showers",
        95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"}


async def _get_weather(args: dict[str, Any], notify: Notify) -> str:
    city = str(args.get("city", "")).strip()
    async with httpx.AsyncClient(timeout=10) as c:
        geo = (await c.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": city, "count": 1})).json()
        if not geo.get("results"):
            return f"no location found for {city!r}"
        g = geo["results"][0]
        w = (await c.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": g["latitude"], "longitude": g["longitude"],
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
        })).json()["current"]
    return (f"{g['name']}, {g.get('country', '')}: {w['temperature_2m']:.0f}°C "
            f"(feels like {w['apparent_temperature']:.0f}°C), "
            f"{_WMO.get(w['weather_code'], 'unknown conditions')}, "
            f"wind {w['wind_speed_10m']:.0f} km/h")


def _expert_tool(cfg: Config, llm: httpx.AsyncClient) -> Tool:
    async def fn(args: dict[str, Any], notify: Notify) -> str:
        r = await llm.post("/chat/completions", json={
            "model": cfg.llm.model,
            "messages": [
                {"role": "system", "content":
                    "Answer for a voice assistant that will read your answer aloud: correct, "
                    "concrete, at most 3 short sentences, no lists or markdown."},
                {"role": "user", "content": str(args.get("question", ""))}],
            "max_tokens": 400, "temperature": 0.3})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    return Tool("ask_expert",
                "Ask a much stronger expert model a question that needs reasoning, math, code, "
                "or detailed knowledge beyond small talk.",
                _obj({"question": {"type": "string", "description": "self-contained question"}},
                     ["question"]), fn, heavy=True)


def _video_tool(cfg: Config) -> Tool:
    base = cfg.tools.video_url.rstrip("/")

    async def poll(job_id: str, notify: Notify) -> None:
        async with httpx.AsyncClient(base_url=base, timeout=30) as c:
            while True:
                await asyncio.sleep(5)
                j = (await c.get(f"/videos/{job_id}")).json()
                status = j.get("status")
                if status == "completed":
                    notify("generate_video",
                           f"video {job_id} is ready: {base}/videos/{job_id}/content")
                    return
                if status in ("failed", "cancelled", "expired"):
                    notify("generate_video", f"video {job_id} {status}: {j.get('error')}")
                    return

    async def fn(args: dict[str, Any], notify: Notify) -> str:
        async with httpx.AsyncClient(base_url=base, timeout=30) as c:
            r = await c.post("/videos", json={"prompt": str(args.get("prompt", "")),
                                              "seconds": 5, "size": "512x512"})
            r.raise_for_status()
            job = r.json()
        asyncio.create_task(poll(job["id"], notify))
        return f"video generation started (job {job['id']}); it takes a few minutes"

    return Tool("generate_video", "Generate a short video clip from a text description.",
                _obj({"prompt": {"type": "string", "description": "detailed visual description"}},
                     ["prompt"]), fn, heavy=True)


def builtin_tools(cfg: Config, llm: httpx.AsyncClient) -> list[Tool]:
    tools = [Tool("get_current_time", "Current local date and time.", _obj({}, []), _get_time)]
    if cfg.tools.weather:
        tools.append(Tool("get_weather", "Current weather for a city.",
                          _obj({"city": {"type": "string"}}, ["city"]), _get_weather))
    if cfg.tools.expert:
        tools.append(_expert_tool(cfg, llm))
    if cfg.tools.video_url:
        tools.append(_video_tool(cfg))
    return tools


# ---------------------------------------------------------------- MCP

class McpTools:
    """Keeps stdio MCP server sessions open and exposes their tools as `<server>__<tool>`."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()

    async def start(self, servers: list[McpServerConfig]) -> list[Tool]:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        tools: list[Tool] = []
        for s in servers:
            try:
                params = StdioServerParameters(command=s.command, args=s.args, env=s.env or None)
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                listed = await session.list_tools()
            except Exception:
                log.exception("MCP server %s failed to start", s.name)
                continue
            for t in listed.tools:
                # mcp>=2 renamed inputSchema -> input_schema; accept both.
                schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
                tools.append(Tool(f"{s.name}__{t.name}", t.description or t.name,
                                  schema or _obj({}, []), self._caller(session, t.name)))
            log.info("MCP %s: %d tools", s.name, len(listed.tools))
        return tools

    @staticmethod
    def _caller(session, name: str) -> ToolFn:
        async def fn(args: dict[str, Any], notify: Notify) -> str:
            res = await session.call_tool(name, args)
            parts = [getattr(c, "text", None) or json.dumps(c.model_dump()) for c in res.content]
            is_error = getattr(res, "is_error", None) or getattr(res, "isError", False)
            return ("ERROR: " if is_error else "") + "\n".join(parts)
        return fn

    async def close(self) -> None:
        await self._stack.aclose()
