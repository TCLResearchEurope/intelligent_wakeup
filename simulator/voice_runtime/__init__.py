"""Local multi-agent voice runtime.

Front-end: MiniCPM-o 4.5 full-duplex (llama-omni-server /backend WebSocket) talks to the user.
Back-end: a router LLM (Qwen3.8 on gufo) reads the live transcript, calls tools / MCP / other
models, and injects results into the front-end's context, which then speaks them.
"""
