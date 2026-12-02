"""Model switcher: one big model on the GPU at a time (Qwen3.8 Flash-Next LLM  <->  MiniMax H3 video).

Both are gufo servers and each needs most of the box's memory, so switching means unload, then load:
  qwen -> h3: `svc.sh stop gufo` (the baseline LLM on :8080), then `gufo serve video` on :8090
  h3 -> qwen: stop the H3 server (its own pid file; svc.sh's `pgrep -x gufo` cannot tell the two apart),
              then `svc.sh start gufo` (the exact baseline command line, waits until /v1/models answers)

Every switch is recorded as steps (unload / load) with wall time and GTT before/after, and pushed to
subscribers (SSE /api/llm/stream). The browser shows the active model, since when it is loaded and how long the
last switch took, and the H3 video jobs (POST /api/video ... proxied to :8090).
"""
from __future__ import annotations

import asyncio
import glob
import logging
import os
import re
import signal
import time
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
GUFO = os.environ.get("IWSIM_GUFO_BIN", "/home/tcl/projects/gufo/build/release/gufo")
H3_DIR = os.environ.get("IWSIM_H3_DIR", "/srv/llm/models/MiniMax-H3")
H3_PORT = 8090
H3_PID = ROOT / "data" / "h3-serve.pid"
H3_JOBS = ROOT / "data" / "h3-jobs"
H3_LOG = ROOT / "logs" / "h3-serve.log"
# gufo muxes the MP4 with FFmpeg (H.264 + AAC). The box has no system ffmpeg; data/ffmpeg-headless is a Nix GC
# root to the same ffmpeg-headless package gufo's flake uses.
FFMPEG_DIR = os.environ.get("IWSIM_FFMPEG_DIR", str(ROOT / "data" / "ffmpeg-headless" / "bin"))
# presets exposed in the UI -> gufo model names (exact = released schedule; fast/aggressive are gufo's approximations)
H3_PRESETS = {"exact": "minimax-h3", "fast": "minimax-h3-fast", "aggressive": "minimax-h3-aggressive"}

# How models are swapped:
#   local      -- this Linux box: svc.sh for the LLM, `gufo serve video` started here (default)
#   llama-swap -- an llama-swap router in front of gufo (Windows host, container): it starts/stops the gufo
#                 processes itself; we load a model by requesting /upstream/<id>/health and unload with /unload
#   fixed      -- just the LLM at the configured URL, no switching (no video)
BACKEND = os.environ.get("IWSIM_SWITCH_BACKEND", "local")
SWAP_URL = os.environ.get("IWSIM_SWAP_URL", "http://host.docker.internal:8080").rstrip("/")
QWEN_ID = os.environ.get("IWSIM_QWEN_ID", "qwen3.8-flash-next")      # llama-swap model ids
H3_ID = os.environ.get("IWSIM_H3_ID", "minimax-h3")
if BACKEND == "llama-swap":
    _QWEN_URL, _H3_URL = f"{SWAP_URL}/upstream/{QWEN_ID}", f"{SWAP_URL}/upstream/{H3_ID}"
else:
    _QWEN_URL = os.environ.get("IWSIM_QWEN_URL", "http://127.0.0.1:8080")
    _H3_URL = f"http://127.0.0.1:{H3_PORT}"
MODELS: dict[str, dict[str, Any]] = {
    # label shown in the UI; k8s profiles that serve another LLM (e.g. Gemma) set IWSIM_LLM_LABEL
    "qwen": {"label": os.environ.get("IWSIM_LLM_LABEL", "Qwen3.8 Flash-Next"), "kind": "llm", "url": _QWEN_URL,
             "id": QWEN_ID},
    "h3": {"label": "MiniMax H3", "kind": "video", "url": _H3_URL, "id": H3_ID},
}
_swap_models: set[str] = set()      # ids llama-swap is configured with (refreshed by detect)


def gtt_used_gib() -> float | None:
    for p in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        try:
            return round(int(open(p).read()) / 2**30, 1)
        except (OSError, ValueError):
            pass
    return None


H3_VERIFIED = Path(H3_DIR) / ".iwsim-verified"   # written after gufo's manifest check passes (full download)


def h3_available() -> bool:
    if BACKEND == "llama-swap":
        return H3_ID in _swap_models
    if BACKEND == "fixed":
        return False
    return H3_VERIFIED.exists() and Path(GUFO).exists()


async def _swap_running() -> dict[str, str]:
    """llama-swap: {model id: state} of the running upstream processes; also refreshes the configured ids."""
    async with httpx.AsyncClient(base_url=SWAP_URL, timeout=5) as c:
        try:
            ms = (await c.get("/v1/models")).json().get("data", [])
            _swap_models.clear()
            _swap_models.update(m.get("id", "") for m in ms)
        except (httpx.HTTPError, ValueError):
            pass
        r = (await c.get("/running")).json()
    return {m.get("model", ""): m.get("state", "") for m in r.get("running", [])}


class ModelSwitcher:
    def __init__(self) -> None:
        self.active: str | None = None
        self.phase = "unknown"                  # ready | switching | error | none
        self.since: float | None = None         # epoch when the active model became ready
        self.last: dict[str, Any] | None = None  # last switch record
        self.error = ""
        self.steps: list[dict[str, Any]] = []   # steps of the switch in progress
        self.subscribers: set[asyncio.Queue] = set()
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ state
    async def _up(self, name: str) -> bool:
        if BACKEND == "llama-swap":       # never probe through /upstream: that would load the model
            try:
                return (await _swap_running()).get(MODELS[name]["id"]) == "ready"
            except (httpx.HTTPError, ValueError):
                return False
        if BACKEND == "fixed" and name == "h3":
            return False
        url = MODELS[name]["url"] + ("/v1/models" if name == "qwen" else "/health")
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                r = await c.get(url)
                return r.status_code == 200 and (name != "qwen" or BACKEND == "fixed" or "qwen3.8-flash-next" in r.text)
        except httpx.HTTPError:
            return False

    async def detect(self) -> None:
        if self.phase == "switching":
            return
        for name in ("qwen", "h3"):
            if await self._up(name):
                if self.active != name or self.since is None:
                    self.active = name
                    self.since = (_proc_start_epoch("llm" if name == "qwen" else "video") if BACKEND == "local" else None) \
                        or time.time()
                self.phase = "ready"
                return
        self.active, self.phase = None, "none"

    def snapshot(self) -> dict[str, Any]:
        return {"active": self.active, "label": MODELS[self.active]["label"] if self.active else None,
                "kind": MODELS[self.active]["kind"] if self.active else None, "phase": self.phase,
                "since": self.since, "last": self.last, "steps": self.steps, "error": self.error,
                "gtt_used_gib": gtt_used_gib(), "h3_available": h3_available(),
                "models": {k: {"label": v["label"], "kind": v["kind"]} for k, v in MODELS.items()}, "backend": BACKEND}

    async def _publish(self) -> None:
        snap = self.snapshot()
        for q in list(self.subscribers):
            q.put_nowait(snap)

    # ------------------------------------------------------------------ switching
    async def switch(self, target: str) -> None:
        if target not in MODELS:
            raise ValueError(f"unknown model {target}")
        if target == "h3" and not h3_available():
            raise RuntimeError(f"MiniMax H3 is not available: no checkpoint in {H3_DIR}")
        async with self._lock:
            await self.detect()
            if self.active == target and self.phase == "ready":
                return
            src, t0 = self.active, time.time()
            self.phase, self.error, self.steps = "switching", "", []
            await self._publish()
            try:
                if src:
                    await self._step("unload", src, self._unload(src))
                await self._step("load", target, self._load(target))
            except Exception as e:      # leave a clear error; the user can switch again
                log.exception("model switch failed")
                self.phase, self.error = "error", str(e)
                self.active = None
                self.last = {"from": src, "to": target, "ok": False, "error": str(e), "steps": self.steps,
                             "at": t0, "total_s": round(time.time() - t0, 1)}
                await self._publish()
                return
            self.active, self.phase, self.since = target, "ready", time.time()
            self.last = {"from": src, "to": target, "ok": True, "steps": self.steps, "at": t0,
                         "total_s": round(time.time() - t0, 1)}
            await self._publish()

    async def _step(self, kind: str, model: str, coro) -> None:
        step = {"kind": kind, "model": model, "label": MODELS[model]["label"], "start": time.time(),
                "end": None, "gtt_before": gtt_used_gib(), "gtt_after": None}
        self.steps.append(step)
        await self._publish()
        await coro
        step["end"], step["gtt_after"] = time.time(), gtt_used_gib()
        step["seconds"] = round(step["end"] - step["start"], 1)
        await self._publish()

    async def _svc(self, *args: str, timeout: float = 600) -> None:
        # user-driven switch from the web UI: not a measurement, so svc.sh's bench-lock guard is waived
        with open(ROOT / "logs" / "speech-team" / "services.log", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}\tweb-ui\tmodel switch: svc.sh {' '.join(args)}\n")
        p = await asyncio.create_subprocess_exec(
            str(ROOT / "scripts" / "speech" / "svc.sh"), *args, cwd=str(ROOT), env={**os.environ, "SVC_NOLOCK_OK": "1"},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        out, _ = await asyncio.wait_for(p.communicate(), timeout)
        if p.returncode != 0:
            raise RuntimeError(f"svc.sh {' '.join(args)} failed: {out.decode(errors='replace')[-300:]}")

    async def _unload(self, name: str) -> None:
        if BACKEND == "llama-swap":
            async with httpx.AsyncClient(base_url=SWAP_URL, timeout=120) as c:
                (await c.get("/unload")).raise_for_status()
            for _ in range(600):
                if MODELS[name]["id"] not in await _swap_running():
                    return
                await asyncio.sleep(0.2)
            raise RuntimeError(f"llama-swap did not stop {MODELS[name]['id']} in 120 s")
        if BACKEND == "fixed":
            raise RuntimeError("model switching is off (IWSIM_SWITCH_BACKEND=fixed)")
        if name == "qwen":
            await self._svc("stop", "gufo")
        else:
            pid = self._h3_pid()
            if pid:
                os.kill(pid, signal.SIGTERM)
                for _ in range(300):
                    if not _alive(pid):
                        break
                    await asyncio.sleep(0.1)
                else:
                    os.kill(pid, signal.SIGKILL)
            H3_PID.unlink(missing_ok=True)

    async def _load(self, name: str) -> None:
        if BACKEND == "llama-swap":       # any request through /upstream/<id> makes llama-swap start it (and wait)
            async with httpx.AsyncClient(timeout=900) as c:
                r = await c.get(MODELS[name]["url"] + "/health")
            if r.status_code != 200:
                raise RuntimeError(f"llama-swap could not start {MODELS[name]['id']}: {r.status_code} {r.text[:200]}")
            return
        if BACKEND == "fixed":
            raise RuntimeError("model switching is off (IWSIM_SWITCH_BACKEND=fixed)")
        if name == "qwen":
            await self._svc("start", "gufo")
            return
        H3_JOBS.mkdir(parents=True, exist_ok=True)
        H3_LOG.parent.mkdir(parents=True, exist_ok=True)
        logf = open(H3_LOG, "ab")
        p = await asyncio.create_subprocess_exec(
            GUFO, "serve", "--host", "127.0.0.1", "--port", str(H3_PORT), "video", "--model", H3_DIR,
            "--root", str(H3_JOBS), cwd=str(ROOT), stdin=asyncio.subprocess.DEVNULL, stdout=logf, stderr=logf,
            env={**os.environ, "PATH": f"{FFMPEG_DIR}:{os.environ.get('PATH', '')}"},
            start_new_session=True, close_fds=True)   # its own session: survives a voice-runtime restart
        logf.close()
        H3_PID.write_text(str(p.pid))
        for _ in range(1200):                         # readiness is metadata-only; weights stream per job
            if p.returncode is not None:
                raise RuntimeError(f"gufo serve video exited ({p.returncode}); see {H3_LOG}")
            if await self._up("h3"):
                return
            await asyncio.sleep(0.25)
        raise RuntimeError("MiniMax H3 server did not become ready in 300 s")

    def _h3_pid(self) -> int | None:
        try:
            pid = int(H3_PID.read_text())
            return pid if _alive(pid) else None
        except (OSError, ValueError):
            return None


_PHASE = re.compile(r"job=(\S+) event=progress phase=(\w+) completed=(\d+) total=(\d+)")


def _read_phases(job: dict[str, Any], off: int) -> int:
    """Follow the H3 server log for this job's stage progress (gufo's API only reports a percentage)."""
    try:
        with open(H3_LOG, "rb") as f:
            f.seek(off)
            data = f.read()
    except OSError:
        return off
    end = data.rfind(b"\n") + 1
    now = time.time()
    for line in data[:end].decode(errors="replace").splitlines():
        m = _PHASE.search(line)
        if not m or m.group(1) != job["id"]:
            continue
        name, done, total = m.group(2), int(m.group(3)), int(m.group(4))
        ph = job["phases"].setdefault(name, {"done0": done, "t0": now, "done": done, "t": now, "total": total})
        if ph["done"] == 0 and done > 0:      # step 0 -> 1 includes loading weights: time steps from step 1
            ph["done0"], ph["t0"] = done, now
        ph["done"], ph["t"], ph["total"] = done, now, total
        job["phase"] = name
    return off + end


def _proc_start_epoch(kind: str) -> float | None:
    """Start time of the gufo process serving `kind` ("llm" or "video"), from /proc (survives our restarts)."""
    try:
        btime = next(int(l.split()[1]) for l in open("/proc/stat") if l.startswith("btime"))
        hz = os.sysconf("SC_CLK_TCK")
    except (OSError, StopIteration, ValueError):
        return None
    best = None
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
            if not argv or not argv[0].endswith(b"gufo") or kind.encode() not in argv:
                continue
            start = btime + int((d / "stat").read_text().rsplit(")", 1)[1].split()[19]) / hz
        except (OSError, ValueError, IndexError):
            continue
        best = start if best is None else min(best, start)
    return best


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                       # a zombie is not alive
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


VIDEOS = ROOT / "data" / "videos"


class VideoJobs:
    """H3 jobs submitted from the browser: proxied to gufo's /v1/videos, watched once per second (status,
    progress, peak GTT), and the finished MP4 copied to data/videos/<id>.mp4 so it outlives gufo's TTL."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}

    async def submit(self, prompt: str, seconds: float, size: str, seed: int | None,
                     preset: str = "exact") -> dict[str, Any]:
        model = H3_PRESETS.get(preset, "minimax-h3")
        if size == "1344x768" and preset == "exact":
            model = "minimax-h3-fullres"
        body: dict[str, Any] = {"model": model, "prompt": prompt, "seconds": seconds, "size": size}
        if seed is not None:
            body["gufo"] = {"seed": seed}
        t = time.time()
        async with httpx.AsyncClient(base_url=MODELS["h3"]["url"], timeout=30) as c:
            r = await c.post("/v1/videos", json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"H3 rejected the job ({r.status_code}): {r.text[:300]}")
        j = r.json()
        job = {"id": j["id"], "prompt": prompt, "seconds": seconds, "size": size, "seed": seed, "preset": preset,
               "submitted": t, "started": None, "completed": None, "status": j.get("status"),
               "progress": j.get("progress", 0), "gtt_start": gtt_used_gib(), "gtt_peak": gtt_used_gib(),
               "error": None, "file": None, "progress_log": [], "phases": {}, "phase": None}
        self.jobs[job["id"]] = job
        asyncio.create_task(self._watch(job))
        return job

    async def _watch(self, job: dict[str, Any]) -> None:
        try:
            log_off = H3_LOG.stat().st_size
        except OSError:
            log_off = 0
        async with httpx.AsyncClient(base_url=MODELS["h3"]["url"], timeout=30) as c:
            while True:
                await asyncio.sleep(1)
                log_off = _read_phases(job, log_off)
                g = gtt_used_gib()
                if g is not None:
                    job["gtt_peak"] = max(job["gtt_peak"] or 0, g)
                try:
                    j = (await c.get(f"/v1/videos/{job['id']}")).json()
                except (httpx.HTTPError, ValueError) as e:
                    job["status"], job["error"] = "failed", f"H3 server unreachable: {e}"
                    job["completed"] = time.time()
                    return
                job["status"], prog = j.get("status"), j.get("progress") or 0
                if prog != job["progress"]:
                    job["progress_log"].append([round(time.time() - job["submitted"], 1), prog])
                job["progress"] = prog
                if job["started"] is None and (job["status"] == "in_progress" or prog > 0):
                    job["started"] = time.time()
                if job["status"] == "completed":
                    VIDEOS.mkdir(parents=True, exist_ok=True)
                    dst = VIDEOS / f"{job['id']}.mp4"
                    async with c.stream("GET", f"/v1/videos/{job['id']}/content") as r:
                        r.raise_for_status()
                        with open(dst, "wb") as f:
                            async for chunk in r.aiter_bytes():
                                f.write(chunk)
                    job["file"], job["completed"] = str(dst), time.time()
                    return
                if job["status"] in ("failed", "cancelled", "expired"):
                    job["error"] = (j.get("error") or {}).get("message") or job["status"]
                    job["completed"] = time.time()
                    return

    def view(self, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if not job:
            return None
        now = time.time()
        out = {k: v for k, v in job.items() if k not in ("file", "phases")}
        ph = job["phases"].get(job["phase"] or "")
        if ph:          # current stage from the H3 log: step n/N, seconds per step (measured), time left in it
            out["stage"] = {"name": job["phase"], "done": ph["done"], "total": ph["total"]}
            if ph["done"] > ph["done0"] and ph["t"] > ph["t0"]:
                step_s = (ph["t"] - ph["t0"]) / (ph["done"] - ph["done0"])
                out["stage"]["step_s"] = round(step_s, 1)
                out["stage"]["left_s"] = round(max(0.0, step_s * (ph["total"] - ph["done"]) - (now - ph["t"])))
        out["elapsed_s"] = round((job["completed"] or now) - job["submitted"], 1)
        out["queued_s"] = round((job["started"] or job["completed"] or now) - job["submitted"], 1)
        out["content_url"] = f"/api/video/{job_id}/content" if job["file"] else None
        return out

    async def cancel(self, job_id: str) -> None:
        async with httpx.AsyncClient(base_url=MODELS["h3"]["url"], timeout=30) as c:
            await c.delete(f"/v1/videos/{job_id}")


H3_TOOL = {"type": "function", "function": {
    "name": "make_video",
    "description": (
        "Generate a short video clip with sound on this device with the MiniMax H3 video model. Use it whenever "
        "the user asks you to make, generate, render or show a video. While the video renders (a few minutes) you "
        "are unloaded from memory and reloaded afterwards with this conversation; the video is shown to the user "
        "automatically. Before calling, tell the user in one short sentence that you are starting the video and "
        "that it takes a few minutes."),
    "parameters": {"type": "object", "required": ["prompt"], "properties": {"prompt": {"type": "string", "description": (
        "One concrete visual scene in English, at most 80 words: subject, action, setting, camera, lighting, "
        "mood and sounds. A single continuous shot, no scene cuts, no dialogue text.")}}}}}


async def video_handoff(switcher: ModelSwitcher, videos: VideoJobs, prompt: str, prefs: dict[str, Any],
                        emit) -> str:
    """LLM -> video -> LLM: unload Qwen, load H3, render, unload H3, reload Qwen. The conversation lives in the
    voice runtime, so the reloaded LLM just gets the whole history (and this tool result) on its next request."""
    prompt = prompt.strip()
    if not prompt:
        return "ERROR: empty video prompt"
    if not h3_available():
        return "ERROR: the MiniMax H3 video model is not installed on this box"
    if switcher.phase == "switching":
        return "ERROR: a model switch is already running, try again in a minute"
    seconds = float(prefs.get("seconds", 5))
    size, preset = str(prefs.get("size", "512x512")), str(prefs.get("preset", "fast"))
    t0 = time.time()
    rec: dict[str, Any] = {"prompt": prompt, "seconds": seconds, "size": size, "preset": preset}
    await emit({"type": "handoff", "stage": "start", **rec})
    job = None
    try:
        await switcher.switch("h3")
        if switcher.active != "h3":
            return f"ERROR: could not load MiniMax H3: {switcher.error}"
        rec["to_h3_s"] = switcher.last["total_s"] if switcher.last else None
        job = await videos.submit(prompt, seconds, size, None, preset)
        await emit({"type": "handoff", "stage": "rendering", "id": job["id"], **rec})
        while job["completed"] is None:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        if job and job["completed"] is None:
            asyncio.create_task(videos.cancel(job["id"]))
        raise
    except Exception as e:
        log.exception("video hand-off failed")
        rec["error"] = str(e)
    finally:
        # always bring the LLM back, even if the session went away (shielded from cancellation)
        await emit({"type": "handoff", "stage": "reloading", **rec})
        back = asyncio.ensure_future(switcher.switch("qwen"))
        try:
            await asyncio.shield(back)
        except asyncio.CancelledError:
            pass
        rec["to_qwen_s"] = switcher.last["total_s"] if switcher.last and switcher.last.get("to") == "qwen" else None
        rec["total_s"] = round(time.time() - t0, 1)
        if job:
            rec.update(id=job["id"], status=job["status"], render_s=round((job["completed"] or time.time()) - job["submitted"], 1))
        await emit({"type": "handoff", "stage": "done", "ok": bool(job and job["status"] == "completed"), **rec})
    if rec.get("error") or not job:
        return f"ERROR: video generation failed: {rec.get('error', 'unknown')}"
    if job["status"] != "completed":
        return f"ERROR: video generation {job['status']}: {job['error']}"
    return (f"The video is ready and is now shown to the user ({seconds:g} s, {size}, with sound; rendered in "
            f"{rec['render_s']:.0f} s). Tell the user briefly that it is ready.")
