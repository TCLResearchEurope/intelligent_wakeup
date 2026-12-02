# tts (speech eval, phase 2) notes

## 2026-11-30
- 17:30 Started (phase-2 TTS shortlist EN/DE/FR/ZH). Reusing aibox-speech-bench tts_bench (no edits there; my
  wrappers/extra engines in speech_eval/tts/). Raw results -> reports/speech/data/tts/. Wavs -> /srv/llm/benchmarks/speech/tts_runs/.
- Downloads (nice 19) -> /srv/llm/models/tts/p2/ (sherpa tts-models release: Piper DE/FR/EN/ZH voices, Kitten v0.8 fp32,
  Matcha ljspeech/baker, Melo EN). ~2 GB.
- Supertonic-3 (sherpa int8, already on disk): 31 langs incl. de/fr, NO zh; code MIT but **model OpenRAIL-M** (use
  restrictions) -> flagged, measured as reference only.
- Pocket TTS (Kyutai): weights CC-BY-4.0.
- Kokoro FR: via kokoro-onnx (espeak fr) + ff_siwis; sherpa 2.x Kokoro has no espeak -> no FR in sherpa.
- 17:55 Licence scan (web: Piper MODEL_CARDs, HF cards, sherpa docs). Clean (permissive/CC0/CC-BY): Piper DE thorsten-medium
  (CC0, base rdh CC0), DE kerstin-medium (HF only), DE/FR mls (HF only), FR siwis-medium (CC-BY 4.0), EN joe (CC0), kristin (PD),
  en_GB cori (PD/CC-BY), ZH chaowen (CC0); Kokoro v1.0/v1.1 Apache (ff_siwis = SIWIS CC-BY); Kitten v0.8 + KittenTTS-2 nano/mini
  Apache (v2 nano/mini have de/fr, not in sherpa yet); Matcha en ljspeech (PD); Coqui css10 de/fr in sherpa (BSD-3, LibriVox PD).
  EXCLUDED: Piper lessac* (Blizzard research licence -> phase-1 "piper-en" lessac is NOT shippable), ryan (NC-SA), hfc_female (NC-SA),
  pavoque (NC-SA), xiao_ya (Baker NC), fr tom (AGPL), vits-mms (NC), matcha zh-baker (NC). FLAGGED: Piper huayan (licence
  "Unknown", phase-1 piper-zh), amy, thorsten-high/low + kerstin/siwis/gilles-low (lessac/Ryan base), M-AILABS (eva_k, ramona),
  upmc (CC-BY-SA), matcha-zh-en (Apache card, undisclosed data on Baker recipe), Supertonic-3 (OpenRAIL-M), Chatterbox (MIT but watermark),
  ZipVoice (Emilia NC). espeak-ng (G2P for Piper/Kokoro non-ZH/Kitten) is GPL-3.0 -> legal must OK it (separate process/lib).
- 18:00 Harness committed (7b17a29, 4cc3d6b). data's DE/FR TTS sets not there yet (SendMessage to data failed: not reachable)
  -> own sets speech_eval/tts/texts/tts2-{de,fr} (20 replies), tts2-tn-{de,fr} (25 TN), tts2-tnho-{de,fr} (15 TN HOLD-OUT,
  written after my rules TN was frozen). Will rerun on data's sets if they appear.
- DE/FR round trip: Parakeet-TDT 0.6B v3 int8 (asr's phase-2 candidate) + rescore.py (num2words both sides, WER + CER w/o spaces).
- TN: NeMo TN (Apache) builds grammars 17-40 s first time (cache .far -> 0.5-2.7 s init); DE NeMo per-item ~0.4-0.55 s
  (niced, untimed) and poor (3.250 -> "drei punkt zwei fünf null", € kept). WeTextProcessing zh/en ok. KittenTTS 2 nano/mini
  (Apache, de/fr) runs via `kittenml` (ONNX; DE/FR G2P = espeak, EN G2P = BART via torch).
- 18:14 global OOM killed my queue (tts-queue1) + MOS loop (MOS ran unlocked then — my fault in part; now inside lock).
  Partial results kept: kokoro-onnx(-int8) EN idle runs + load probe, thorsten/coqui DE on my own sets.
- 19:05 Resumed with queue2 (speech_eval/tts/queue2.sh): data's tts-smoke/tn-{de,fr} are now the DE/FR sets (my tts2-* sets
  kept only as TN hold-out tts2-tnho-*). MOS, NeMo TN builds, KittenTTS/Chatterbox all inside bench.lock holds.
- 21:15 LICENCE CORRECTION (devops/lead were right): the sherpa-onnx tts-models Piper tarballs are the OLD checkpoints;
  their MODEL_CARDs say "Finetuned from U.S. English lessac voice (medium)" for de thorsten-medium, fr siwis-medium,
  fr upmc-medium, en joe-medium; zh chaowen (sherpa) is "Finetuned from Xiao Ya" (Baker, NC). -> all FLAGGED.
  My 17:55 note quoted the UPSTREAM HF cards (rhasspy/piper-voices, Piper 1.5 retrains): thorsten-medium = rdh base (CC0),
  siwis-medium/kerstin-medium/chaowen = hifi_tts_92 base (CC-BY 4.0), joe = rdh. Those are different files.
  Clean from-scratch in sherpa: en_US kristin-medium, en_GB cori-medium (LibriVox PD).
  Action: downloaded the Piper 1.5 ONNX (thorsten, kerstin, siwis, joe -> /srv/llm/models/tts/p2/piper15-*) and run them
  with my own onnxruntime engine (engines2.Piper15Engine; sherpa can't merge Piper 1.5 vowel clusters). queue3.sh.
- espeak-ng (GPL-3.0) is a runtime dep of Piper (all), Kokoro EN/FR via kokoro-onnx, KittenTTS v0.8 + v2 DE/FR.
  espeak-free options: ZH all (lexicon/jieba/pinyin), EN sherpa-Kokoro lexicon frontend, KittenTTS-2 EN (CMUdict+BART),
  DE/FR only Coqui css10 (character input, BSD-3/PD), Supertonic-3 (characters; OpenRAIL-M) and Chatterbox (graphemes, heavy).
## 2026-12-01
- 01:45 07-tts-shortlist.md v1 written. PICKS FOR BUNDLING (devops; SendMessage to devops not reachable -> here):
  * tts-en: Kokoro-82M v1.0 int8-dynamic (/srv/llm/models/tts/kokoro-v1.0-variants/model_quantized.onnx + voices-v1.0.bin,
    voice af_heart, kokoro-onnx, 4 thr) = your existing tts-en-kokoro-82m-v1.0-int8 bundle. Alt: Piper 1.5 en_US-joe-medium.
  * tts-de: KittenTTS 2 nano DE int8 (/srv/llm/models/tts/p2/kitten-tts-2-nano/kitten_tts_2_nano_de.onnx + voices_de.npz,
    config.json, vocab.json; voice Anna; pip kittenml, ONNX backend) -> NEW engine "kittenml". Alt: Piper 1.5
    de_DE-thorsten-medium (/srv/llm/models/tts/p2/piper15-de_DE-thorsten-medium) -> NEW engine "piper15"
    (speech_eval/tts/engines2.py:Piper15Engine).
  * tts-fr: KittenTTS 2 mini (kitten_tts_2_mini.onnx + voices_fr.npz, voice Camille). Alt: Piper 1.5 fr_FR-siwis-medium (piper15).
  * tts-zh: Kokoro v1.1-zh sherpa fp32 (/srv/llm/models/tts/sherpa/kokoro-multi-lang-v1_1, sid zf_001, sherpa-offline-tts)
    + WeTextProcessing ZH TN in front. Alt: MeloTTS zh_en (sherpa).
  * Licences: Apache/CC0/CC-BY as in 07 §5; espeak-ng GPL-3.0 flagged for legal (all DE/FR/EN picks use it, ZH does not).
  * Do NOT bundle the sherpa Piper tarballs (lessac base) or sherpa chaowen (Baker NC base).
