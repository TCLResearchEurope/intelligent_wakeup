"""Round-trip ASR floor (owner: asr): the reference ASR on the *human* reference recordings of
data's Seed-TTS items (ref_audio), so TTS round-trip WER/CER can be read against it.
    cd aibox-speech-bench && uv run python /home/tcl/projects/intelligent_wakeup-sim/speech_eval/bench/rt_floor.py tts-smoke-en tts-smoke-zh
Accuracy only (no timing) -> no bench lock needed."""
import json
import sys

import soundfile as sf
import soxr

from asr_bench.scoring import Score, tokens
from tts_bench.runner import RT_ASR
from asr_bench.engines import build_sherpa

out = {}
for t in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"/srv/llm/benchmarks/speech/tts/{t}.jsonl")]
    rows = [r for r in rows if r.get("ref_audio")]
    lang = rows[0]["lang"]
    d, kind = RT_ASR[lang]
    rec, _ = build_sherpa(d, kind, 4, "cpu", "")
    sc = Score(lang=lang)
    for r in rows:
        a, sr = sf.read(r["ref_audio"], dtype="float32")
        if a.ndim > 1:
            a = a.mean(1)
        s = rec.create_stream()
        s.accept_waveform(16000, soxr.resample(a, sr, 16000) if sr != 16000 else a)
        rec.decode_stream(s)
        sc.add_pair(tokens(r["spoken"], lang), tokens(s.result.text, lang))
    out[t] = {"asr": d.rsplit("/", 1)[-1], "n": len(rows), "metric": "CER" if lang == "zh" else "WER", "error_pct": round(sc.all.wer, 2)}
    print(t, out[t])
json.dump(out, open("/home/tcl/projects/intelligent_wakeup-sim/reports/speech/data/asr/rt_floor.json", "w"), indent=1)
