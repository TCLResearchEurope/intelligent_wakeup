"""User-perceived metrics for runner.py output.

    uv run python speech_eval/product/analyze.py <run_dir>/<mode> [--asr]  -> <run_dir>/<mode>/summary.json

Per turn (times relative to the user's ground-truth speech end, from the rendered input):
  ttfa        first audio the user hears (client playback start, incl. 50 ms client buffer)
  ttft        first reply text (assistant_delta) -- text mode's "first audio"
  answer_done last reply text event (assistant_text) for this turn
  talk_over   assistant audio playing while the user is still speaking (cut-in), seconds
  splits      number of user_text events (ASR utterances) produced by this one turn
  barge_stop  for barge turns started while audio was playing: seconds from the user's speech
              start until the playback goes silent for >= 0.6 s
  gaps        silences > 2 s inside the reply's playback
Per scenario: phantom user turns (ASR utterances outside any user turn: self-hearing / noise),
false flushes (audio_flush with no user speech nearby), playback heard (ASR of play.wav per turn
with --asr), expectation checks on the reply text and on what was heard.
"""
import argparse
import json
import os
import re
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OSR = 24000


def load_play(path: str) -> np.ndarray:
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def active(x: np.ndarray, hop_s: float = 0.02, thr_db: float = -45) -> np.ndarray:
    hop = int(hop_s * OSR)
    n = len(x) // hop
    db = 20 * np.log10(np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    return db > thr_db


def silent_from(act: np.ndarray, t: float, need_s: float = 0.6, hop_s: float = 0.02) -> float | None:
    """First time >= t at which playback stays silent for need_s."""
    i, need = int(t / hop_s), int(need_s / hop_s)
    run = 0
    while i < len(act):
        run = run + 1 if not act[i] else 0
        if run >= need:
            return (i - need + 1) * hop_s
        i += 1
    return None


def gaps(act: np.ndarray, t0: float, t1: float, hop_s: float = 0.02, min_s: float = 2.0) -> list:
    seg = act[int(t0 / hop_s):int(t1 / hop_s)]
    idx = np.where(seg)[0]
    if len(idx) < 2:
        return []
    d = np.diff(idx) * hop_s
    return [round(float(g), 2) for g in d if g >= min_s]


def norm(s: str) -> str:
    return re.sub(r"[^\w一-鿿°]+", " ", s.lower()).strip()


def check(expect: dict, text: str, tools: list[str]) -> dict:
    t = text.lower()
    out = {}
    if expect.get("any"):
        out["any"] = any(k.lower() in t for k in expect["any"])
    if expect.get("all"):
        out["all"] = all(k.lower() in t for k in expect["all"])
    if expect.get("all_fuzzy"):
        tt = norm(text).replace(" ", "")
        out["all_fuzzy"] = all(norm(k).replace(" ", "")[:5] in tt for k in expect["all_fuzzy"])
    if expect.get("none"):
        out["none"] = not any(k.lower() in t for k in expect["none"])
    if expect.get("cjk"):
        out["cjk"] = bool(re.search(r"[一-鿿]", text))
    if "tool" in expect:
        want = expect["tool"]
        out["tool"] = (not tools) if want is None else any(want in n for n in tools)
    return out


def analyze(d: str, do_asr: bool) -> dict:
    meta = json.load(open(f"{d}/meta.json"))
    evs = [json.loads(line) for line in open(f"{d}/events.jsonl")]
    play = load_play(f"{d}/play.wav")
    act = active(play)
    audio = [e for e in evs if e["type"] == "_audio"]
    for a in audio:     # client playback: segments scheduled after a flush were never heard
        fl = [f for f in meta["flushes"] if a["rx"] <= f + 0.01]
        if fl and fl[0] < a["at"] + a["dur"]:
            a["dur"] = round(max(0.0, fl[0] - a["at"]), 3)
    audio = [a for a in audio if a["dur"] > 0]
    turns = meta["turns"]
    starts = [t["start"] for t in turns] + [meta["duration"] + 5]
    res_turns = []
    for k, t in enumerate(turns):
        t0, t1, nxt = t["start"], t["end"], starts[k + 1]
        win = [e for e in evs if t0 - 0.3 <= e["rx"] < nxt]
        heard = [a for a in audio if a["at"] >= t1 - 0.2 and a["at"] < nxt]
        over = sum(max(0.0, min(a["at"] + a["dur"], t1) - max(a["at"], t0)) for a in audio
                   if a["at"] < t1 and a["at"] + a["dur"] > t0 and not t["playing_at_start"])
        deltas = [e for e in win if e["type"] == "assistant_delta" and e["rx"] >= t0]
        texts = [e for e in win if e["type"] == "assistant_text" and e["rx"] >= t0]
        tools = [e for e in win if e["type"] == "tool_result"]
        utt = [e for e in evs if e["type"] == "user_text" and t0 - 0.3 <= e["rx"] <= nxt and not e.get("typed")]
        utt = [u for u in utt if u["rx"] <= t1 + 3.0] if k + 1 < len(turns) else [u for u in utt if u["rx"] <= t1 + 3.0]
        lat = [e for e in win if e["type"] == "turn_latency"]
        reply = "".join(e["text"] for e in texts) if meta["mode"] == "duplex" else (texts[0]["text"] if texts else "")
        r = {"turn": k, "user": t["text"], "start": t0, "end": t1,
             "asr": [u["text"] for u in utt], "splits": len(utt),
             "ttfa": round(heard[0]["at"] - t1, 3) if heard else None,
             "ttft": round(deltas[0]["rx"] - t1, 3) if deltas else None,
             "answer_done": round(texts[-1]["rx"] - t1, 3) if texts else None,
             "talk_over_s": round(over, 2),
             "tools": [f"{e['name']}({json.dumps(e.get('args', {}), ensure_ascii=False)})"
                       for e in tools],
             "tool_ms": [e.get("ms") for e in tools],
             "router": [e.get("ms") for e in win if e["type"] == "router_decision"],
             "nudges": sum(e["type"] == "nudge" for e in win),
             "server_latency": {k2: v for k2, v in lat[0].items() if k2 not in ("type", "rx", "t")} if lat else None,
             "reply": reply}
        # tool turns: when does the answer (not the filler) start to play?
        t_res = [e["rx"] for e in win if (e["type"] == "tool_result" and e.get("ok")) or
                 (e["type"] == "injected" and "[Tool result]" in e.get("text", ""))]
        if t_res and heard:
            after = [a for a in heard if a["rx"] > min(t_res)]
            r["tool_answer_audio"] = round(after[0]["at"] - t1, 3) if after else None
        if heard:
            end_play = max(a["at"] + a["dur"] for a in heard)
            r["play_s"] = round(sum(a["dur"] for a in heard), 2)
            r["gaps"] = gaps(act, heard[0]["at"], min(end_play, nxt))
        if t["trigger"]["type"] == "barge":
            r["barge_playing"] = t["playing_at_start"]
            if t["playing_at_start"]:
                stop = silent_from(act, t0)
                r["barge_stop"] = round(stop - t0, 3) if stop is not None else None
                fl = [f for f in meta["flushes"] if f >= t0 - 0.3]
                r["flush_after_start"] = round(fl[0] - t0, 3) if fl else None
        res_turns.append(r)
    # phantom user turns: ASR utterances not explained by a user turn
    win_ok = [(t["start"] - 0.5, t["end"] + 3.0) for t in turns]
    phantom = [e for e in evs if e["type"] == "user_text" and not e.get("typed")
               and not any(a <= e["rx"] <= b for a, b in win_ok)]
    false_flush = [f for f in meta["flushes"] if not any(t["start"] - 0.3 <= f <= t["end"] + 1.5 for t in turns)]
    out = {"id": meta["id"], "mode": meta["mode"], "typed": meta["typed"], "lang": meta["lang"],
           "category": meta["category"], "turns": res_turns,
           "phantom_user_turns": [{"rx": e["rx"], "text": e["text"]} for e in phantom],
           "false_flushes": false_flush, "flushes": meta["flushes"],
           "errors": [e for e in evs if e["type"] in ("error", "router_error", "omni_closed")],
           "assistant_audio_s": round(sum(a["dur"] for a in audio), 2)}
    if do_asr and meta["mode"] != "text" and len(play):
        from transcribe import transcribe
        lang = "zh" if meta["lang"].startswith("zh") else "en"
        for k, r in enumerate(res_turns):
            a0 = int(r["start"] * OSR)
            a1 = int(min(starts[k + 1], len(play) / OSR) * OSR)
            seg = play[a0:a1]
            y = np.interp(np.arange(0, len(seg), OSR / 16000), np.arange(len(seg)), seg).astype(np.float32) if len(seg) else seg
            r["heard"] = transcribe(y, lang) if len(y) > 1600 and np.max(np.abs(y)) > 0.01 else ""
        if not turns:     # false-trigger scenario: anything said at all?
            y = np.interp(np.arange(0, len(play), OSR / 16000), np.arange(len(play)), play).astype(np.float32)
            out["heard"] = transcribe(y, "en") if np.max(np.abs(y)) > 0.01 else ""
    for k, r in enumerate(res_turns):
        exp = turns[k].get("expect") or {}
        names = [x.split("(")[0] for x in r["tools"]]
        r["check_text"] = check(exp, r["reply"], names)
        if "heard" in r:
            r["check_heard"] = check({k2: v for k2, v in exp.items() if k2 != "tool"}, r["heard"], names)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--asr", action="store_true")
    a = ap.parse_args()
    res = []
    for sid in sorted(os.listdir(a.run)):
        d = f"{a.run}/{sid}"
        if os.path.exists(f"{d}/meta.json"):
            res.append(analyze(d, a.asr))
    json.dump(res, open(f"{a.run}/summary.json", "w"), ensure_ascii=False, indent=1)
    for s in res:
        print(f"== {s['id']} ({s['mode']}{' typed' if s['typed'] else ''}) phantom={len(s['phantom_user_turns'])} "
              f"false_flush={len(s['false_flushes'])} err={len(s['errors'])}")
        for r in s["turns"]:
            print(f"  t{r['turn']} ttfa={r['ttfa']} ttft={r['ttft']} done={r['answer_done']} splits={r['splits']} "
                  f"over={r['talk_over_s']} barge={r.get('barge_stop')} tools={r['tools']} "
                  f"ok_text={r['check_text']} ok_heard={r.get('check_heard')}")
            print(f"     user: {r['user']} | asr: {r['asr']}")
            print(f"     reply: {r['reply'][:300]!r}")
            if "heard" in r:
                print(f"     heard: {r['heard'][:300]!r}")
        for p in s["phantom_user_turns"]:
            print(f"  PHANTOM {p}")


if __name__ == "__main__":
    main()
