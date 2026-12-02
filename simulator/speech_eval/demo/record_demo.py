#!/usr/bin/env python3
"""Record a real push-to-talk demo session for the replay page (owner: lead). Stdlib only.

Drives the real speech bundles (deliverables/speech-models) and the real LLM (Flash-Next on gufo :8080) through
a scripted scenario, sampling memory every 100 ms. Policy shown = the one recommended in 08: load the ASR *and*
TTS bundles on PTT press, unload both right after the reply has been spoken.

Per turn: PTT down -> spawn ASR + TTS bundle processes (--stdin, models load while the user speaks) ->
wait for the clip's duration (the user speaking) -> PTT up: send the clip to ASR -> transcript -> pause the
background LLM job, ask the LLM for a one-sentence reply -> TTS -> close both processes (unload).
Between turns the LLM keeps generating (background "agent work", 32-token requests; gufo serves one at a time).

Output dir: timeline.json (samples + events + turns) and audio/*.wav (user clips + TTS replies).
Run under the bench lock:
    flock logs/speech-team/bench.lock .venv/bin/python speech_eval/demo/record_demo.py --out /srv/llm/benchmarks/speech/demo/run1
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "speech"))
import memsample  # noqa: E402  (devops sampler helpers: gpu_metrics, k10temp)
BUNDLES = REPO / "deliverables" / "speech-models"
VENV_PY = str(REPO / ".venv" / "bin" / "python")
AUD = Path("/srv/llm/benchmarks/speech/audio")

TEXT_PROMPT = "Can you plan my Saturday? A morning run, groceries, and dinner with friends at seven."
TURNS = [
    dict(lang="en", kind="text", prompt=TEXT_PROMPT, asr=None, tts=None, bg=False),
    dict(lang="en", clip=AUD / "cv-en/common_voice_en_18312785.wav", ref="Do you have Hugo's phone number?",
         asr="asr-multi-parakeet-tdt-0.6b-v3-int8", tts="tts-en-kokoro-82m-v1.0-int8", bg=False),
    dict(lang="de", clip=AUD / "cv-de/common_voice_de_17441239.wav", ref="Hat Frankfurt mehr Einwohner als Gießen?",
         asr="asr-multi-parakeet-tdt-0.6b-v3-int8", tts="tts-de-kittentts2-nano", bg=False),
    dict(lang="fr", clip=AUD / "cv-fr/common_voice_fr_17840033.wav", ref="Qu’est-ce que tu es en train de faire ?",
         asr="asr-multi-parakeet-tdt-0.6b-v3-int8", tts="tts-fr-kittentts2-mini", bg=True),
    dict(lang="zh", clip=AUD / "cv-zh/common_voice_zh-CN_18995319.wav", ref="邪马台国在哪里？",
         asr="asr-multi-qwen3-asr-0.6b-int8", tts="tts-zh-kokoro-82m-v1.1-zh-fp32", bg=True),
    dict(lang="en", kind="dictation", clip=AUD / "long-en/lspc_1284-1181_0.wav", clip_s=40.0,
         asr="asr-multi-parakeet-tdt-0.6b-v3-i8mm-dictation", tts=None, bg=True),
]
LANG_NAME = {"en": "English", "de": "German", "fr": "French", "zh": "Chinese"}
BG_PROMPT = ("The following is a long, detailed technical report about on-device speech recognition, written for "
             "engineers.\n\nChapter 1. Sampling and quantization\n\n")

T0 = time.time()
# Unique per recording, appended to the system prompts: the shared prefix may be cached, the rest must be prefilled
# (otherwise identical prompts from an earlier run come straight from gufo's prefix cache and prefill looks free).
SESSION = os.urandom(4).hex()
events: list[dict] = []
samples: list[dict] = []
llm_tokens = 0                       # cumulative generated tokens (background + replies)
speech_pids: dict[int, str] = {}     # pid -> role label ("asr" / "tts")
lock = threading.Lock()
stop_all = False


def now() -> float:
    return round(time.time() - T0, 3)


def ev(kind: str, **kw) -> None:
    e = {"t": now(), "kind": kind, **kw}
    with lock:
        events.append(e)
    print(json.dumps(e, ensure_ascii=False), file=sys.stderr, flush=True)


# ---------------------------------------------------------------- sampling
def meminfo() -> dict:
    out = {}
    with open("/proc/meminfo") as f:
        for ln in f:
            k, v = ln.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "Cached", "SwapTotal", "SwapFree"):
                out[k] = int(v.split()[0]) / 2**20
    return out


def rss_gib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def children(pid: int) -> list[int]:
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            kids = [int(x) for x in f.read().split()]
    except OSError:
        return []
    out = list(kids)
    for k in kids:
        out += children(k)
    return out


def cpu_times() -> tuple[int, int]:
    with open("/proc/stat") as f:
        p = [int(x) for x in f.readline().split()[1:]]
    idle = p[3] + p[4]
    return sum(p), idle


def sampler(svc: dict, interval: float) -> None:
    last = cpu_times()
    while not stop_all:
        m = meminfo()
        tot, idle = cpu_times()
        dt, di = tot - last[0], idle - last[1]
        last = (tot, idle)
        with lock:
            roles = dict(speech_pids)
        sp = {"asr": 0.0, "tts": 0.0}
        for pid, role in roles.items():
            sp[role] += rss_gib(pid) + sum(rss_gib(c) for c in children(pid))
        s = {"t": now(), "avail": round(m["MemAvailable"], 3), "cached": round(m["Cached"], 3),
             "swap_used": round(m["SwapTotal"] - m["SwapFree"], 3),
             "cpu": round(100 * (1 - di / dt), 1) if dt else 0.0,
             "asr": round(sp["asr"], 4), "tts": round(sp["tts"], 4), "llm_tok": llm_tokens}
        g = memsample.gpu_metrics()
        s.update({"socket_w": round(g.get("socket_w", 0), 1), "cpu_w": round(g.get("cpu_w", 0), 1),
                  "gfx_w": round(g.get("gfx_w", 0), 1),
                  "dram_gbs": round(g.get("dram_read_gbs", 0) + g.get("dram_write_gbs", 0), 2)})
        if memsample.K10:
            try:
                s["tctl"] = int(open(f"{memsample.K10}/temp1_input").read()) / 1000
            except (OSError, ValueError):
                pass
        for name, pid in svc["pids"].items():
            s[f"rss_{name}"] = round(rss_gib(pid) + sum(rss_gib(c) for c in children(pid)), 3)
        with lock:
            samples.append(s)
        time.sleep(interval)


# ---------------------------------------------------------------- LLM
llm_reqs: list[dict] = []


def stream(path: str, body: dict, on_text=None, kind: str = "background") -> dict:
    global llm_tokens
    body = {**body, "stream_options": {"include_usage": True}}
    usage: dict = {}
    t_start = now()
    conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=120)
    t0 = time.time()
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    if r.status != 200:
        raise RuntimeError(f"LLM HTTP {r.status}: {r.read()[:200]!r}")
    text, ttft, n = "", None, 0
    pieces: list = []
    while True:
        ln = r.readline()
        if not ln:
            break
        ln = ln.strip()
        if not ln.startswith(b"data:"):
            continue
        d = ln[5:].strip()
        if d == b"[DONE]":
            break
        try:
            j = json.loads(d)
        except ValueError:
            continue
        if j.get("usage"):
            usage = j["usage"]
        ch = (j.get("choices") or [{}])[0]
        piece = ch.get("text") or (ch.get("delta") or {}).get("content") or ""
        if piece:
            n += 1
            llm_tokens += 1
            text += piece
            if kind != "background":
                pieces.append([now(), piece])
            if ttft is None:
                ttft = time.time() - t0
                t_first = now()
                if on_text:
                    on_text()
    conn.close()
    with lock:
        llm_reqs.append({"kind": kind, "t0": t_start, "t_first": t_first if ttft is not None else None, "t_end": now(),
                         "tokens": usage.get("completion_tokens", n), "prompt_tokens": usage.get("prompt_tokens"),
                         "cached_tokens": usage.get("cached_tokens"),
                         "prefill_tps": round(usage.get("prompt_tokens_per_second") or 0, 1),
                         "server_tps": round(usage.get("completion_tokens_per_second") or 0, 2)})
    return {"pieces": pieces, "text": text, "ttft_s": round(ttft or 0, 3), "tokens": n, "wall_s": round(time.time() - t0, 3)}


bg_run = threading.Event()
bg_idle = threading.Event()


def background_llm() -> None:
    while not stop_all:
        if not bg_run.is_set():
            bg_idle.set()
            time.sleep(0.02)
            continue
        bg_idle.clear()
        try:
            stream("/v1/completions", {"model": "qwen3.8-flash-next", "prompt": BG_PROMPT, "max_tokens": 32,
                                        "stream": True, "ignore_eos": True, "temperature": 0.7, "cache_prompt": True})
        except Exception as e:  # noqa: BLE001
            ev("llm_error", error=str(e)[:200])
            time.sleep(1)
    bg_idle.set()


def pause_bg() -> None:
    bg_run.clear()
    bg_idle.wait(timeout=10)


# ---------------------------------------------------------------- bundles
class Bundle:
    def __init__(self, name: str, role: str, extra: list[str]):
        man = json.loads((BUNDLES / name / "manifest.json").read_text())
        py = man["runtime"].get("python_bin") or VENV_PY
        self.name, self.role = name, role
        self.p = subprocess.Popen([py, str(BUNDLES / name / "run.py"), "--stdin", "--json", "--print-markers", *extra],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  bufsize=1, close_fds=True)
        with lock:
            speech_pids[self.p.pid] = role
        self.markers: list[tuple[float, str]] = []
        self.ready = threading.Event()
        self.marker_cv = threading.Condition()
        threading.Thread(target=self._err, daemon=True).start()
        ev("load_start", role=role, bundle=name, pid=self.p.pid)

    def _err(self) -> None:
        for ln in self.p.stderr:
            ln = ln.rstrip("\n")
            t = now()
            if ln.startswith("READY"):
                self.ready.set()
                ev("ready", role=self.role, bundle=self.name, info=ln)
            elif ln.startswith(("TEXT", "AUDIO", "PARTIAL")):
                with self.marker_cv:
                    self.markers.append((t, ln))
                    self.marker_cv.notify_all()
                if ln.startswith("PARTIAL"):
                    ev("partial", role=self.role, text=ln.split("] ", 1)[-1], info=ln.split("]")[0] + "]")

    def ask(self, line: str) -> dict:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        out = self.p.stdout.readline()
        return json.loads(out) if out.strip() else {}

    def close(self) -> None:
        try:
            self.p.stdin.close()
        except OSError:
            pass
        self.p.wait(timeout=60)
        with lock:
            speech_pids.pop(self.p.pid, None)
        ev("unloaded", role=self.role, bundle=self.name, rc=self.p.returncode)


def envelope(path: Path, hop: float = 0.05) -> list[float]:
    """Peak-normalised RMS per hop (for the mic / speaker level meters)."""
    import array
    import math
    with wave.open(str(path)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        return []
    a = array.array("h", raw)
    if ch > 1:
        a = a[::ch]
    step = max(1, int(sr * hop))
    vals = []
    for i in range(0, len(a), step):
        seg = a[i:i + step]
        vals.append(math.sqrt(sum(x * x for x in seg) / len(seg)) if seg else 0.0)
    m = max(vals) or 1.0
    return [round(v / m, 3) for v in vals]


def cut_clip(src: Path, dst: Path, seconds: float | None) -> float:
    with wave.open(str(src)) as w:
        sr, n = w.getframerate(), w.getnframes()
        keep = n if not seconds else min(n, int(seconds * sr))
        frames = w.readframes(keep)
        params = w.getparams()
    with wave.open(str(dst), "wb") as o:
        o.setparams(params)
        o.writeframes(frames)
    return keep / sr


def svc_pids() -> dict:
    pids = {}
    for name, pat in (("gufo", "gufo serve"), ("omni", "llama-omni-server"), ("voice", "voice-runtime --config")):
        r = subprocess.run(["pgrep", "-of", pat], capture_output=True, text=True)
        if r.stdout.strip():
            pids[name] = int(r.stdout.split()[0])
    return pids


def gpu_static() -> dict:
    """GPU-side (GTT) memory per service from svc.sh status (static while they run)."""
    r = subprocess.run([str(REPO / "scripts/speech/svc.sh"), "status"], capture_output=True, text=True)
    out = {}
    for ln in r.stdout.splitlines():
        parts = ln.split()
        if not parts:
            continue
        name = parts[0]
        for p in parts:
            if p.startswith("gpu="):
                out[name] = float(p[4:].rstrip("GiB"))
    return out


# ---------------------------------------------------------------- scenario
def run_text_turn(i: int, t: dict, gap: float) -> dict:
    rec = {"bg": bool(t.get("bg")), "i": i, "lang": t["lang"], "kind": "text", "prompt": t["prompt"],
           "asr_bundle": None, "tts_bundle": None}
    rec["t_type_start"] = now()
    ev("typing_start", turn=i)
    time.sleep(len(t["prompt"]) / 14.0)                  # the test bot types at ~14 characters/s
    rec["t_send"] = now()
    ev("text_sent", turn=i, text=t["prompt"])
    pause_bg()
    r = stream("/v1/chat/completions", {"model": "qwen3.8-flash-next", "stream": True, "max_tokens": 160,
                                         "temperature": 0.3, "messages": [
                                             {"role": "system", "content": "You are the assistant on a home Intelligent Wakeup Sim. "
                                              f"Reply in English in at most three short sentences. No markdown. Session {SESSION}."},
                                             {"role": "user", "content": t["prompt"]}]}, kind="text")
    if t.get("bg"):
        bg_run.set()
    rec["reply"], rec["reply_pieces"] = r["text"].strip(), r["pieces"]
    rec["t_reply"] = now()
    ev("llm_reply", turn=i, text=rec["reply"])
    rec["t_done"] = now()
    time.sleep(gap)
    return rec


def run_turn(i: int, t: dict, outdir: Path, gap: float) -> dict:
    if t.get("kind") == "text":
        return run_text_turn(i, t, gap)
    kind = t.get("kind", "command")
    clip = outdir / "audio" / f"turn{i}_user.wav"
    dur = cut_clip(t["clip"], clip, t.get("clip_s"))
    rec = {"bg": bool(t.get("bg")), "user_env": envelope(clip), "i": i, "lang": t["lang"], "kind": kind, "user_audio": f"audio/{clip.name}", "user_audio_s": round(dur, 2),
           "ref": t.get("ref"), "asr_bundle": t["asr"], "tts_bundle": t["tts"]}
    t_press = now()
    ev("ptt_down", turn=i, lang=t["lang"], mode=kind)
    extra = ["--long", "--partials"] if kind == "dictation" else []
    asr = Bundle(t["asr"], "asr", extra)
    tts = Bundle(t["tts"], "tts", ["-o", str(outdir / "audio" / f"turn{i}_tts")]) if t["tts"] else None
    rec["t_press"] = t_press
    time.sleep(max(0.0, t_press + dur - now()))          # the user is speaking
    rec["t_release"] = now()
    ev("ptt_up", turn=i)
    asr.ready.wait(timeout=60)
    res = asr.ask(str(clip))
    rec["t_text"] = now()
    rec["text"] = res.get("text", "")
    rec["asr_decode_s"] = res.get("decode_s")
    ev("transcript", turn=i, text=rec["text"])
    # unload the ASR in the background: the transcript goes to the LLM right away, as a real app would do
    closer = threading.Thread(target=asr.close)
    closer.start()
    if tts:
        pause_bg()
        ev("llm_reply_start", turn=i)
        sys_prompt = (f"You are a voice assistant on a home Intelligent Wakeup Sim. Reply in {LANG_NAME[t['lang']]} with one short "
                      f"spoken sentence (max 20 words). No markdown, no emoji, no lists. Session {SESSION}.")
        r = stream("/v1/chat/completions", {"model": "qwen3.8-flash-next", "stream": True, "max_tokens": 60,
                                             "temperature": 0.3, "messages": [
                                                 {"role": "system", "content": sys_prompt},
                                                 {"role": "user", "content": rec["text"]}]}, kind="reply")
        if t.get("bg"):
            bg_run.set()
        rec["reply"], rec["reply_pieces"] = r["text"].strip(), r["pieces"]
        rec["llm_ttft_s"], rec["llm_wall_s"] = r["ttft_s"], r["wall_s"]
        rec["t_reply"] = now()
        ev("llm_reply", turn=i, text=rec["reply"])
        tts.ready.wait(timeout=60)
        (outdir / "audio" / f"turn{i}_tts").mkdir(exist_ok=True)
        t_send = now()
        tts.p.stdin.write(rec["reply"].replace("\n", " ") + "\n")
        tts.p.stdin.flush()
        with tts.marker_cv:
            tts.marker_cv.wait_for(lambda: any(m[1].startswith("AUDIO") for m in tts.markers), timeout=60)
        out = tts.p.stdout.readline()
        info = json.loads(out) if out.strip() else {}
        rec["tts_ttfa_s"] = info.get("ttfa_s")
        rec["tts_synth_s"] = info.get("synth_s")
        rec["t_tts_sent"] = t_send
        rec["t_first_audio"] = round(t_send + float(info.get("ttfa_s") or 0), 3)
        wavs = sorted((outdir / "audio" / f"turn{i}_tts").glob("*.wav"))
        if wavs:
            dst = outdir / "audio" / f"turn{i}_reply.wav"
            shutil.move(str(wavs[0]), dst)
            with wave.open(str(dst)) as w:
                rec["reply_audio_s"] = round(w.getnframes() / w.getframerate(), 2)
            rec["reply_audio"] = f"audio/{dst.name}"
            rec["reply_env"] = envelope(dst)
        shutil.rmtree(outdir / "audio" / f"turn{i}_tts", ignore_errors=True)
        ev("first_audio", turn=i, at=rec["t_first_audio"])
        # the reply plays; keep the process until the audio would have finished, then unload
        time.sleep(max(0.0, rec["t_first_audio"] + rec.get("reply_audio_s", 0) - now()))
        tts.close()
    closer.join()
    rec["t_done"] = now()
    time.sleep(gap)
    return rec


def main() -> int:
    global stop_all
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.1)
    ap.add_argument("--lead", type=float, default=6.0, help="seconds of LLM-only work before the first turn")
    ap.add_argument("--gap", type=float, default=5.0)
    a = ap.parse_args()
    outdir = Path(a.out)
    (outdir / "audio").mkdir(parents=True, exist_ok=True)
    m = meminfo()
    if m["MemAvailable"] < 10:
        print(f"MemAvailable {m['MemAvailable']:.1f} GiB < 10 GiB, refusing to start", file=sys.stderr)
        return 2
    svc = {"pids": svc_pids(), "gpu_gib": gpu_static()}
    threading.Thread(target=sampler, args=(svc, a.interval), daemon=True).start()
    threading.Thread(target=background_llm, daemon=True).start()
    ev("session_start", mem_total=round(m["MemTotal"], 2))
    time.sleep(a.lead)
    turns = []
    for i, t in enumerate(TURNS):
        if t.get("bg") and not bg_run.is_set():
            ev("agent_task_start")
            bg_run.set()
            time.sleep(a.gap)
        turns.append(run_turn(i, t, outdir, a.gap))
    pause_bg()
    ev("session_end")
    time.sleep(0.5)
    stop_all = True
    time.sleep(0.3)
    doc = {"recorded": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(T0)), "host": os.uname().nodename,
           "mem_total_gib": round(m["MemTotal"], 2), "interval_s": a.interval, "services": svc,
           "llm": "Flash-Next (qwen3.8-flash-next, gufo, 4-bit, ~82 GiB GTT)", "turns": turns, "events": events, "llm_requests": llm_reqs,
           "samples": samples}
    (outdir / "timeline.json").write_text(json.dumps(doc, ensure_ascii=False))
    print(f"wrote {outdir/'timeline.json'}: {len(samples)} samples, {len(events)} events", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
