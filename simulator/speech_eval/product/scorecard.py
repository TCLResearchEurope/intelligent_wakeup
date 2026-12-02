"""Aggregate analyze.py summaries into per-architecture metrics (JSON + per-turn CSV).

    uv run python speech_eval/product/scorecard.py --run r1=/srv/.../runs/r1 --run r2=... \
        --out reports/speech/data/product
"""
import argparse
import csv
import json
import os
import statistics as st


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 2) if xs else None


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="tag=run_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, agg = [], {}
    for spec in a.run:
        tag, d = spec.split("=", 1)
        for mode in sorted(os.listdir(d)):
            f = f"{d}/{mode}/summary.json"
            if not os.path.exists(f):
                continue
            S = json.load(open(f))
            key = f"{tag}/{mode}"
            m = {"scenarios": len(S), "turns": 0, "first_turn_plain": [], "later_plain": [], "tool_first": [],
                 "tool_answer": [], "ttft": [], "barge_stop": [], "barge_n": 0, "phantom": 0,
                 "false_flush": 0, "splits_gt1": 0, "talk_over": 0, "checks": 0, "checks_ok": 0,
                 "heard_checks": 0, "heard_ok": 0, "errors": 0}
            for s in S:
                m["phantom"] += len(s["phantom_user_turns"])
                m["false_flush"] += len(s["false_flushes"])
                m["errors"] += len(s["errors"])
                for r in s["turns"]:
                    m["turns"] += 1
                    tool = bool(r["tools"])
                    lat = r["ttfa"] if mode != "text" and not s["typed"] else r["ttft"]
                    if r.get("barge_playing") is not None:
                        if r.get("barge_playing"):
                            m["barge_n"] += 1
                            m["barge_stop"].append(r.get("barge_stop"))
                    elif tool:
                        m["tool_first"].append(lat)
                        m["tool_answer"].append(r.get("tool_answer_audio") if mode != "text" else r["answer_done"])
                    elif r["turn"] == 0:
                        m["first_turn_plain"].append(lat)
                    else:
                        m["later_plain"].append(lat)
                    m["ttft"].append(r["ttft"])
                    m["splits_gt1"] += r["splits"] > 1
                    m["talk_over"] += r["talk_over_s"] > 0.3
                    for k, v in r["check_text"].items():
                        m["checks"] += 1; m["checks_ok"] += bool(v)
                    for k, v in (r.get("check_heard") or {}).items():
                        m["heard_checks"] += 1; m["heard_ok"] += bool(v)
                    rows.append({"run": key, "scenario": s["id"], "lang": s["lang"], "category": s["category"],
                                 "turn": r["turn"], "ttfa": r["ttfa"], "ttft": r["ttft"],
                                 "answer_done": r["answer_done"], "tool_answer_audio": r.get("tool_answer_audio"),
                                 "barge_stop": r.get("barge_stop"), "splits": r["splits"],
                                 "talk_over_s": r["talk_over_s"], "tools": ";".join(r["tools"]),
                                 "check_text": json.dumps(r["check_text"]),
                                 "check_heard": json.dumps(r.get("check_heard")),
                                 "user": r["user"], "asr": " | ".join(r["asr"]), "reply": r["reply"][:400],
                                 "heard": (r.get("heard") or "")[:400]})
            out = {k: v for k, v in m.items() if not isinstance(v, list)}
            for k in ("first_turn_plain", "later_plain", "tool_first", "tool_answer", "ttft", "barge_stop"):
                out[k] = {"n": len([x for x in m[k] if x is not None]), "missing": sum(x is None for x in m[k]),
                          "p50": med(m[k]), "p90": pct(m[k], 0.9), "max": max([x for x in m[k] if x is not None], default=None)}
            agg[key] = out
    json.dump(agg, open(f"{a.out}/scorecard.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{a.out}/turns.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(agg, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
