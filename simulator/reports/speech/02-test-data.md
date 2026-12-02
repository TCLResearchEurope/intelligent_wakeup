# 02 — Test data for on-device ASR / TTS evaluation

Owner: `data`. Status: 2026-11-26. All sets are built by committed scripts in `speech_eval/data/` and are
deterministic: selection uses sha1 ordering, and randomness comes from fixed seeds. Audio lives under
`/srv/llm/benchmarks/speech/` (44 GB of the 60 GB cap) and is never committed. Manifests live in
`/srv/llm/benchmarks/speech/manifests/`, and small ones are also copied to `speech_eval/data/manifests/`.
Per-set counts are in `reports/speech/data/data/set_stats.json`, which `prepare.py` writes.

## TL;DR — what to run

| purpose | sets | size |
|---|---|---|
| quick ASR check | `smoke-en`, `smoke-zh` (plus `smoke-noisy-en/zh`) | 13.5 + 10 min per language |
| quick check, commercially clean licenses only | `smoke-en-open`, `smoke-zh-open` | 11.5 / 9 min |
| report numbers (each fits in a ≤ 20 min locked run) | `<set>-30m` for ls-test-clean, ls-test-other, fleurs-en, cv-en, slurp-test, aishell1-test, fleurs-zh, cv-zh, wenet-test-net, wenet-test-meeting, ascend-test, aishell4-test-nonoverlap | 0.5 h each |
| noise robustness (paired) | `noisy-{en,zh}-{clean, noise-snr10/5/0, babble-snr10/5, music-snr10/5, reverb, reverb-noise-snr10}` | 20 min × 10 conditions per language |
| assistant entities (SYNTHETIC) | `cmd-synth-en`, `cmd-synth-zh` | 180 / 170 utts |
| far-field ZH (real meetings) | `aishell4-test` (all), `aishell4-test-nonoverlap` (+`-30m`), `aishell4-test-stream` (continuous sessions) | 12.1 / 8.9 / 0.5 h; 20 sessions |
| far-field / conversational (EN) | existing `/srv/llm/benchmarks/asr`: AMI ihm/sdm, CHiME-6 worn/far | see aibox-speech-bench README |
| TTS | `tts-smoke-{en,zh}`, `seedtts-{en,zh,zh-hard}`, `tts-assistant-*`, `tts-tn-*`, `tts-long-*`, `tts-soak-*` | see §2 |
| interaction / latency | 19 cases in `/srv/llm/benchmarks/speech/cases/` | 15 min total |
| soak | `soak-conv-en` + `soak-conv-zh` (conversational), `soak-2h-en-dense`, `soak-2h-dense`, `soak-3h` | 9.5 h |

How to run an ASR set (any engine in aibox-speech-bench):

```sh
cd ../aibox-speech-bench
ASR_DATA=/srv/llm/benchmarks/speech uv run python -m asr_bench run -e parakeet -s smoke-en
ASR_DATA=/srv/llm/benchmarks/speech uv run python -m asr_bench run -e sherpa \
    --model /srv/llm/models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17 --lang zh -s smoke-zh
```

## 0. Manifest format (extends the asr_bench format)

The format is `asr_bench`'s. Each line is one recording: `{"id", "set", "lang", "src", "audio", "mixdown", "segments": [...]}`.
- **Short-utterance sets:** the recording-level `audio` is `null`. Each segment has its own 16 kHz mono PCM16 wav
  (`audio`, `start`=0, `end`=duration), and segments are grouped by speaker into recordings.
  `meeting_time` puts a speaker's utterances on a synthetic timeline with 1 s gaps. This lets
  `-m stream` rebuild a continuous mic signal, as it already does for AMI.
- **Soak streams:** one recording with a real `audio` file and timed segments.
- **Fields added to the format** (asr_bench ignores fields it doesn't know; `lang` is read by its `guess_lang`, so ZH is scored as CER):
  - recording-level and segment-level `lang` (`en`, `zh`, or `mixed` for soak)
  - `src`: the sub-corpus, for per-source breakdowns of smoke sets
  - `cond`: clean / close / far / conversational / noise condition
  - `synthetic` (bool)
  - `aug`: exact noise file, offset, RIR and SNR used
  - source metadata: `intent` (SLURP), `text_norm` (FLEURS), `gender`/`age`/`accent` (CV), `cs_lang` (ASCEND), `written` and `category` (commands)
- **TTS sets** are JSONL with one item per line: `{"id", "set", "lang", "category", "text", "spoken", "prompt_audio", "prompt_text", "ref_audio"}`.
  - `text` is the TTS input, in written form.
  - `spoken` is the expected verbalization. Round-trip WER/CER is computed against it.
  - `aibox-speech-bench/tts_bench` reads the same fields.

## 1. ASR sets

All audio was converted to 16 kHz mono PCM16 with soxr HQ. The hour counts below are speech
duration (sum of utterance lengths).

| set | lang | source (as downloaded) | license | utts | hours | spk | conditions | intended use |
|---|---|---|---|---:|---:|---:|---|---|
| `ls-test-clean` | en | LibriSpeech test-clean, HF `openslr/librispeech_asr` parquet | CC BY 4.0 | 2620 | 5.40 | 40 | read audiobooks, clean | standard EN reference |
| `ls-test-other` | en | LibriSpeech test-other (same) | CC BY 4.0 | 2939 | 5.34 | 33 | read, harder speakers | EN robustness |
| `fleurs-en` | en | FLEURS en_us test, HF `google/fleurs` (`data/en_us/audio/test.tar.gz` + tsv) | CC BY 4.0 | 647 | 1.77 | n/a* | read Wikipedia sentences, varied mics | EN/ZH parallel comparison |
| `fleurs-zh` | zh | FLEURS cmn_hans_cn test (same) | CC BY 4.0 | 945 | 3.07 | n/a* | read, contains Latin names | ZH read speech |
| `cv-en` | en | Common Voice 17.0 en test, **shard 0 of 19** (HF mirror `fixie-ai/common_voice_17_0`) | CC0 1.0 | 863 | 1.39 | 863† | crowd-sourced, many accents and mics | EN speaker/mic diversity |
| `cv-zh` | zh | Common Voice 21.0 zh-CN test (HF mirror `keeve101/common-voice-21.0-2025-03-14-zh-CN-split`) | CC0 1.0 | 10631 | 17.43 | 2812† | crowd-sourced, some very short utts ("否") | ZH speaker/mic diversity |
| `aishell1-test` | zh | AISHELL-1 test (HF mirror `AudioLLMs/aishell_1_zh_test`); official ids recovered by matching text against `AISHELL/AISHELL-1` `aishell_transcript_v0.8.txt` (all 6920 matched, 20 test speakers S0764–S0916) | Apache 2.0 (OpenSLR 33); the corpus README also says "free for academic use" | 6920 | 9.67 | 20 | read news, hi-fi mic, quiet | standard ZH reference |
| `wenet-test-net` | zh | WenetSpeech TEST_NET (HF mirror `TwinkStart/WenetSpeech`, opus) | **restricted** (see §6) | 24774 | 23.06 | 124 rec. | internet video/podcast, spontaneous | ZH in-the-wild |
| `wenet-test-meeting` | zh | WenetSpeech TEST_MEETING (same) | **restricted** | 8370 | 15.18 | n/a | real meetings, far-field, spontaneous | ZH conversational/far-field |
| `slurp-test` | en | SLURP test, real recordings (HF mirror `marcel-gohsen/slurp`); every prompt is recorded on headset (`cond=close`) and far-field (`cond=far`) mics | text CC BY 4.0, **audio CC BY-NC 4.0** | 13078 | 10.25 | n/a | voice-assistant commands: intents, dates, times, names | assistant-style EN |
| `ascend-test` | zh (mixed) | ASCEND test, HF `CAiRE/ASCEND` | CC BY-SA 4.0 | 1315 | 0.92 | 7 | spontaneous ZH/EN **code-switching** conversation (HK); `cs_lang` ∈ zh/en/mixed | code-switch |
| `aishell4-test` | zh | AISHELL-4 test, HF `AISHELL/AISHELL-4` (20 sessions × ~38 min, 8-ch circular array flac + TextGrid); **channel 0** at 16 kHz; per-speaker TextGrid intervals → utterances, tags `<sil> <%> <$>` removed | CC BY-SA 4.0 (OpenSLR 111) | 10499 | 12.10 | 116 | **real far-field meetings** in large/medium/small conference rooms (`room` field), 4–8 talkers, overlap (`overlap` flag), fan/AC noise | ZH far-field |
| `aishell4-test-nonoverlap` | zh | same, only utterances that overlap no other talker | CC BY-SA 4.0 | 6256 | 8.86 | 116 | far-field, no overlap | ZH far-field ASR accuracy |
| `aishell4-test-stream` | zh | same, one recording per session = the continuous channel-0 wav with timed segments (incl. overlapped) | CC BY-SA 4.0 | 20 sess. | 12.73 h audio | — | true far-field stream | `-m stream` / VAD + endpointing on far-field ZH |
| AMI / CHiME-6 / GSB | en | already in `/srv/llm/benchmarks/asr` | CC BY 4.0 / CC BY-SA 4.0 / CC BY 4.0 | — | — | — | meetings, dinner-party far-field, long-form | conversational/far-field EN (reuse) |

\* FLEURS has no speaker ids. Recordings are grouped by sentence id + gender, which only matters for stream mode.
† The CV "speaker" field is the first 16 hex characters of `client_id`.

**Subsets.**
- `smoke-en` (157 utts, 13.5 min): LS clean 3 min + LS other 2.5 + FLEURS 3 + CV 2.5 + SLURP 2.5. SLURP was
  deduplicated per prompt, so close and far mics are mixed.
- `smoke-zh` (148 utts, 13.5 min): AISHELL 3 min + FLEURS 3 + CV 2.5 + WenetSpeech net 2.5 + meeting 2.5.
  Utterances are 0.5–20 s, picked in sha1("smoke"+id) order.
- `smoke-{en,zh}-open` are the same picks without SLURP and WenetSpeech.
- `<set>-30m` are fixed 30-minute subsets in sha1("std"+id) order, with utterances of 0.5–30 s. ascend-30m only uses utts ≥ 1 s.

**Noisy / reverberant** (`augment.py`, seed 20261126). Each language has a clean base:
- EN, 313 utts / 20 min: LS test-clean 10 min + SLURP close-talk 10 min.
- ZH, 180 utts / 20 min: AISHELL-1 10 min + FLEURS cmn 10 min.

Every base utterance is rendered under every condition, so the sets are paired:
- `clean`
- `noise-snr{10,5,0}`: MUSAN noise, 930 files
- `babble-snr{10,5}`: 4 MUSAN speech talkers
- `music-snr{10,5}`: MUSAN music, 660 files
- `reverb`: one of 325 real RIRs from RIRS_NOISES (RWCP/AIR/REVERB2014), channel 0
- `reverb-noise-snr10`

How the mixing works:
- SNR is computed against active-speech power (frames within 35 dB of the loudest).
- Reverberant speech is aligned to the direct path and rescaled to the dry level.
- If the peak would exceed 0.99, both components are scaled down together, which preserves the SNR.

Every choice is logged per segment in `aug`. Check: realized SNR on 8 ZH utts per condition = target ± 0.01 dB.
`smoke-noisy-{en,zh}` uses one condition per base utterance, round-robin, about 10 min.

**Assistant commands (SYNTHETIC).**
- `text/commands_{en,zh}.tsv` holds 90 prompts each. Each prompt has a `written` form and a `spoken` form (the reference).
- Categories:
  - timers/alarms, reminders, calendar, weather
  - units, math, money, phone numbers
  - media, smart home, navigation, travel (flight/train numbers), shopping
  - knowledge, dates, dialog fragments ("No, the other one", "等一下，停")
  - rare names (Siobhan, Wojciechowska, 诸葛亮, 欧阳)
  - EN/ZH code-switch (10 in ZH, 2 in EN)
- `synth_commands.py` renders every prompt with 2 voices:
  - EN: kokoro-onnx, 10 US/UK voices.
  - ZH: sherpa-onnx Kokoro multi-lang v1.0, 8 voices.
- One Kokoro ZH voice, `zf_xiaoni` (sid 46), was **excluded** after a validation run. Its tones are badly off: SenseVoice CER was 43 % on it vs 3–14 % on the other voices, so its audio does not match the text. ZH therefore uses 7 voices.
- Five ZH prompts were dropped (`airpods`, `chatgpt`, `wifi`, `airbnb`, `iphone`). sherpa silently skips English words that are missing from its lexicon, so the audio would not match the reference.
- **Validation (bench lock, idle, CPU 8 threads, segment mode).** Raw summaries are in `reports/speech/data/data/datacheck/`.
  - Parakeet-v2 int8 on `cmd-synth-en`: WER 7.0 % (180 utts). The audio is intelligible.
  - SenseVoice-2024-07-17 on the first `cmd-synth-zh` (8 voices): CER 25.8 %. Two causes:
    - 72/170 hypotheses contain Arabic digits from SenseVoice ITN, while the references spell numbers in Chinese. This is a scoring mismatch, reported to `asr`. It affects every ZH set containing numbers.
    - The `zf_xiaoni` voice (see above).
  - Excluding both, CER was 19.4 % (a quick script over `hyp.jsonl`, not a bench number).
  - **Rerun on the regenerated set** (7 voices, run `20261126-222756-…-datacheck2`): CER **6.39 %** (sub 77 / ins 27 / del 7 over 1738 ref chars). It ran with asr's fixed ZH scoring (SenseVoice `use_itn=False`, cn2an number normalization). The synthetic ZH audio is intelligible.
- **AISHELL-4 sanity check:** SenseVoice-2024-07-17 on 150 utts of `aishell4-test-nonoverlap-30m`, run `20261127-003205-…-datacheck`. CER 12.33 % (sub 226 / ins 44 / del 132 over 3260 chars), vs 5.76 % on `smoke-zh` (asr's rescored number). That is the expected far-field degradation, and the segments line up with the audio.
- **Caveat:** this is TTS speech. It is cleaner and more regular than real users, so treat WER on it as a lower bound and an entity-coverage check, not as an accuracy claim.
- The TSVs double as a recording script: real readings by 10+ EN and ZH speakers would replace this set (see §7).

## 2. TTS evaluation sets

| set | lang | items | source | license | content |
|---|---|---:|---|---|---|
| `seedtts-en` | en | 1088 | Seed-TTS-eval `en/meta.lst` (HF mirror `yuekai/seed_tts_eval`, `seedtts_testset.tar`) | prompts and targets from Common Voice (CC0); test list from the BytedanceSpeech/seed-tts-eval repo (no data license stated) → **eval only** | zero-shot: prompt wav + prompt text + target text |
| `seedtts-zh` | zh | 2020 | Seed-TTS-eval `zh/meta.lst` | prompts from DiDiSpeech-2 (**research only**) → **eval only** | same, ZH |
| `seedtts-zh-hard` | zh | 400 | Seed-TTS-eval `zh/hardcase.lst` | same | tongue twisters, repetitions |
| `tts-assistant-{en,zh}` | en/zh | 20 / 20 | ours (`text/tts_{en,zh}.tsv`) | ours, free | short assistant replies, questions, emphasis, lists, one long sentence |
| `tts-tn-{en,zh}` | en/zh | 45 / 44 | ours | ours | text-normalization hard cases with the expected spoken form (see below) |
| `tts-long-{en,zh}` | en/zh | 6 / 6 | ours (`text/longform_*.jsonl`) | ours | 150–250-word EN / 250–350-char ZH paragraphs (recipe, explanation, story, news, directions, history) for streaming/chunking and TTFA vs length |
| `tts-smoke-{en,zh}` | en/zh | 62 / 62 | 20 Seed-TTS + all assistant + 20 TN + 2 long | — | quick runs |
| `tts-soak-{en,zh}` | en/zh | 150 / 60 | assistant + TN + Seed-TTS | — | TTS soak loops (devops) |

Text-normalization categories:
- **EN:** cardinal/decimal/large numbers, ordinals, fractions, negatives/°C, ISO, US and abbreviated dates, years, decades, 24 h and a.m./p.m. times, $/€/£/¥, percent, units (km/h, ml, GB, GHz, W, m²), titles and abbreviations (Dr., St., e.g., etc.), acronyms vs words (NASA vs FBI, HTTPS), URL, e-mail, phone numbers, alphanumeric address, Roman numerals, math, ranges with en-dash, scores, versions, codes, flight numbers, symbols (& × + #), heteronyms (read/read, refuse/refuse, wound, dove), rare names and diacritics (Kraków, Zürich), EN with embedded Chinese.
- **ZH:** the same, plus polyphones (行/长/重/曲/还), erhua (哪儿/冰棍儿), surname readings (单于/尉迟), place names (蚌埠/丽水), 幺 for 1 in phone numbers, ZH with embedded English (meeting, Taylor Swift, PPT, iPhone, NVIDIA).

The `spoken` column gives one acceptable verbalization. Round-trip ASR plus the ASR normalizer absorbs most surface variation (for example "twenty twenty six" vs "two thousand twenty six"). Borderline items should get a human listen; product's panel is covering this.

**Reference models for TTS evaluation.** These are integrated by `asr` in `aibox-speech-bench/tts_bench`. I've recorded them here so the data and the protocol stay together.
- **Intelligibility (round-trip):**
  - EN: Parakeet-TDT-0.6B-v2 int8 (sherpa). This deviates from Seed-TTS-eval, which uses Whisper-large-v3. Whisper-large-v3 (MIT) can be added as a sherpa-onnx int8 export if absolute comparability with published Seed-TTS numbers is needed.
  - ZH: Paraformer-zh (sherpa-onnx int8 2025-10-07, `/srv/llm/models/asr/sherpa/…`), as in Seed-TTS-eval.
- **Naturalness:** UTMOS22 strong (SpeechMOS, MIT; `/srv/llm/models/mos/utmos22_strong_step7459_v1.pt`, venv `/srv/llm/envs/mos`) and DNSMOS P.835 (MIT). UTMOSv2 (MIT) has not been installed.
  - UTMOS is trained on English (VCC/BVCC). On ZH it is only a relative indicator, so ZH naturalness needs the listening panel.
- **Speaker similarity** (Seed-TTS SIM, voice cloning only): the WavLM-large-SV checkpoint `wavlm_large_finetune.pth` is on HF `yuekai/seed_tts_eval` (1.3 GB). It has not been downloaded. It is only needed if a voice-cloning TTS (CosyVoice 3 / Qwen3-TTS) is evaluated in zero-shot mode.

## 3. Interaction / latency cases (`interaction_cases.py`)

There are 19 cases in `/srv/llm/benchmarks/speech/cases/<id>/`. Each case directory has:
- `chunk_NNNN.wav`: 1 s chunks in the `scripts/make_case.py` format, so `uv run scripts/e2e_case.py --case <dir>` works.
- `full.wav`
- `case.json`: every turn with start/end, reference text, `source` (real:<set>/<utt> or tts:<voice>), `synthetic` and `expect`.

The `expect` values:

| expect | meaning |
|---|---|
| `respond` | the assistant should answer the turn |
| `interrupt` | barge-in: TTS should stop |
| `no_interrupt` | backchannel |
| `ignore` | background talk |
| `single_turn_part` | first half of a turn split by a pause; must not be answered alone |

The catalog is `speech_eval/data/manifests/cases.jsonl`.

| case | lang | real/synthetic | tests |
|---|---|---|---|
| en_single_real, en_multi_real, en_far_real | en | **real** (SLURP close/far) | TTFA, multi-turn, far-field |
| en_noise_music_real, en_tv_talk_real | en | **real** speech + MUSAN / LibriSpeech background (−10 dB) | false triggers (20 s of music only; TV talk), query over noise |
| en_followup | en | synthetic | context follow-ups |
| en_bargein_stop, en_bargein_correction | en | synthetic | barge-in at 4 s / 2.5 s |
| en_hesitation | en | synthetic | 1.2 s / 0.9 s mid-utterance pauses (endpointing) |
| en_backchannel | en | synthetic | "uh-huh"/"okay" must not interrupt |
| zh_single, zh_followup, zh_bargein_stop, zh_bargein_correction, zh_hesitation, zh_backchannel, zh_codeswitch | zh | synthetic | same as EN |
| zh_noise_babble | zh | synthetic query + real MUSAN babble | false trigger |
| zh_tv_talk | zh | real AISHELL background talk + synthetic query | false trigger |

The ZH cases are synthetic because no real, licensed ZH voice-command recordings were found (§7).

These cases use fixed timing: a barge-in lands at a fixed offset after the user turn, which only approximates "X s after the assistant starts talking". For barge-in and other reactive tests, product's scripted runner is the primary tool (`speech_eval/product/scenarios.json`, inputs in `/srv/llm/benchmarks/speech/product/inputs/`). The cases here are for open-loop e2e runs and regression.

## 4. Soak streams (`soak_stream.py`, for devops)

All three streams are made of real human speech only. Each has a `.wav`, a `.json` timeline (`kind` = query / background_talk / noise) and an asr_bench manifest with the same name (stream mode; score EN and ZH segments separately by `lang`).

| stream | seed | length | queries | background talk | noise beds | pattern |
|---|---|---|---|---|---|---|
| `soak-2h-en-dense` | 9 | 2 h | 708 EN (36.7 min) | 75 (7.6 min) | 51 (12.3 min) | gaps 1–4 s, idle 3–15 s |
| `soak-2h-dense` | 8 | 2 h | 484 EN (25.3 min) + 209 ZH (15.5 min) | 51 (6.0 min) | 54 (15.0 min) | same |
| `soak-conv-en` | 10 | 1.5 h | 1061 EN (57.3 min, 64 % of the stream) | — | 40 (16.1 min) | conversational: 3–8 queries per episode, gaps 0.4–2 s, idle 1–5 s, ~36 % silence |
| `soak-conv-zh` | 11 | 1 h | 566 ZH (42.3 min, 70 %) | — | 26 (13.4 min) | same, ~30 % silence |
| `soak-3h` | 7 | 3 h | 160 EN (8.3 min) + 122 ZH (10.0 min) | 88 (9.3 min) | 23 (13.0 min) | realistic idle: gaps 3–12 s, idle 15–120 s |

- Queries come from SLURP, CV, FLEURS, AISHELL-1 and WenetSpeech-net.
- Background talk is consecutive LibriSpeech test-other utterances at −10 dB, inserted every 20–30 min.
- Noise beds are MUSAN music/noise at SNR 10–20 dB.
- The noise floor is −70 dBFS.
- The output is bit-identical across re-runs (checked with md5 on `soak-2h-en-dense`).
- `soak/soak-conv.txt` lists the two conv wavs (EN block first, then ZH) for devops' `speech_loop.py`.

## 5. Exact build commands

```sh
cd /home/tcl/projects/intelligent_wakeup-sim
nice -n 19 speech_eval/data/fetch.sh fleurs librispeech aishell1 cv slurp seedtts wenetspeech ascend musan rirs aishell4
nice -n 19 uv run speech_eval/data/prepare.py aishell4     # channel-0 session wavs + utterance cuts (TextGrid)
# MUSAN / RIRS_NOISES: extracted with python tarfile(filter="data") / zipfile into raw/musan, raw/rirs (archives then deleted)
nice -n 19 uv run speech_eval/data/prepare.py all          # per-source manifests + 16 kHz wavs
nice -n 19 uv run speech_eval/data/prepare.py smoke std    # smoke-*, smoke-*-open, <set>-30m
nice -n 19 uv run speech_eval/data/augment.py              # noisy-*, smoke-noisy-* (seed 20261126)
nice -n 19 uv run speech_eval/data/tts_sets.py             # TTS JSONL sets (extracts seedtts_testset.tar)
nice -n 19 uv run --with soundfile --with soxr --with pyarrow python speech_eval/data/synth_commands.py
nice -n 19 uv run --with soundfile --with soxr --with pyarrow --with scipy python speech_eval/data/interaction_cases.py
nice -n 19 uv run speech_eval/data/soak_stream.py                                   # soak-3h
nice -n 19 uv run speech_eval/data/soak_stream.py --hours 2 --seed 8 --name soak-2h-dense --dense
nice -n 19 uv run speech_eval/data/soak_stream.py --hours 2 --seed 9 --name soak-2h-en-dense --dense --zh-frac 0
nice -n 19 uv run speech_eval/data/soak_stream.py --hours 1.5 --seed 10 --name soak-conv-en --conv --zh-frac 0
nice -n 19 uv run speech_eval/data/soak_stream.py --hours 1 --seed 11 --name soak-conv-zh --conv --zh-frac 1
```

The scripts with PEP 723 headers run in isolated uv environments, so the shared `pyproject.toml` was not changed.
The scripts that need Kokoro/sherpa use the repo environment plus `--with` overlays.

How downloads were handled:
- Each source went into its own directory under `raw/` and was treated as untrusted.
- Only parquet, tar, TSV and audio data was read from it. No downloaded code was run.
- Tar members were extracted with the `data` filter.

Disk usage:
- raw: 27 GB (MUSAN 12 GB, AISHELL-4 flac 5.2 GB, RIRs 3.5 GB)
- audio: 14 GB
- tts: 1.2 GB
- soak: 0.8 GB
- total: 44 GB

## 6. Licenses — what the BU can rely on

- **Commercially usable with attribution or share-alike:** AISHELL-4 (CC BY-SA 4.0), LibriSpeech, FLEURS, CHiME-6 (CC BY-SA), AMI, GSB (CC BY), Common Voice (CC0), ASCEND (CC BY-SA 4.0), MUSAN (CC / public domain, with commercial-restricting content excluded by its authors), RIRS_NOISES (Apache 2.0), and our own text banks. AISHELL-1 is Apache 2.0 on OpenSLR, but its README says "free for academic use". **BU legal should confirm.**
- **Non-commercial / eval-only:**
  - SLURP audio (CC BY-NC 4.0). This affects `slurp-test`, `smoke-en`, `noisy-en-*` (half of the base) and the `en_*_real` cases.
  - WenetSpeech: the official access requires an application and acceptance of the authors' terms (non-commercial research). We used an unofficial ungated test-only mirror. The BU must obtain official access before using WenetSpeech numbers in its own process.
  - Seed-TTS-eval ZH (DiDiSpeech-2 prompts, research only).
- Use the `smoke-*-open` sets for numbers that must be free of these restrictions.
- **Not used:**
  - KeSpeech: needs a signed application. Unofficial mirrors exist, but they were deliberately not used.
  - MagicData-RAMC (CC BY-NC-ND).
  - The official Common Voice zh-CN test, because CV moved to the Mozilla Data Collective. The CV mirrors are CC0 data, so this is legally fine, but provenance is a mirror.

## 7. Data statements, caveats and gaps

- **Mirror provenance.** Common Voice, AISHELL-1, WenetSpeech, SLURP and Seed-TTS were taken from HF parquet/tar mirrors, not the official distributions.
  - Utterance counts match the official ones for WenetSpeech (24774 / 8370), SLURP test (13078) and FLEURS.
  - The AISHELL-1 mirror has **6920 of the 7176** official test utterances (AudioBench subset). Numbers are therefore not exactly comparable with published AISHELL-1 CER.
  - CV-en is only shard 0 of 19 of the test split.
  - The CV zh-CN mirror is "test" of a re-split of CV 21.0.
- **Speaker coverage.**
  - AISHELL-1 has 20 speakers, all read news.
  - LibriSpeech is audiobooks.
  - ZH spontaneous speech comes only from WenetSpeech (restricted) and ASCEND (HK code-switch, 7 speakers).
  - There is no ZH dialect/accent set (KeSpeech excluded).
  - There are no children's or elderly voices.
- **Far-field ZH.** This is now covered by AISHELL-4 (real meetings, CC BY-SA). Only channel 0 of the array is used. No beamforming is applied, which matches a single-mic box. Rooms are conference rooms, not living rooms. AliMeeting (CC BY-SA 4.0, OpenSLR 119) would add more rooms if needed. It was not downloaded.
- **Real assistant commands.** EN has SLURP (real, NC). For ZH, no licensed real command corpus was found. `cmd-synth-*` and the ZH interaction cases are TTS.
  - **Recommendation:** record the 90+90 command prompts (`text/commands_*.tsv`) and the case scripts with 10–20 BU staff per language on the Intelligent Wakeup Sim mic. That would make the assistant/latency numbers real. Protocol: 16 kHz, read naturally at 1 m and 3 m, room noise logged.
- **Synthetic-on-synthetic bias.** Kokoro produced the synthetic test audio, and Kokoro is also a TTS candidate. Don't use `cmd-synth-*` to compare ASR engines on absolute WER.
- **Noise sets.** Noise is additive and synthetic, and the real RIRs are mostly from large rooms and lecture halls. Real living-room recordings (TV on, kitchen noise) are not covered.
- **Calibration.** None of these sets may be used for quantization calibration or tuning. Ask `data` for a dev split (FLEURS dev, LibriSpeech dev) if one is needed.
- **ZH scoring.** ZH references contain punctuation and sometimes Latin words. CER uses `asr_bench.scoring.normalize_zh`. FLEURS-zh references keep the original mixed-script text, for example Erdoğan.

---
# Phase 2 (2026-11-30): licence-clean acceptance sets for EN / DE / FR / ZH

Phase 2 needs acceptance data that is licence-clean, so every set in this section uses only CC0 or
CC BY 4.0 sources. Every segment carries `license` and `acceptance: true` fields. The sets are built by
`speech_eval/data/phase2.py` (deterministic sha1 order) after `prepare.py fleurs cv`. They use the same
manifest format as §0 and live in `/srv/llm/benchmarks/speech/manifests/`, with copies in
`speech_eval/data/manifests/`. Run them with `ASR_DATA=/srv/llm/benchmarks/speech uv run python -m asr_bench run -e <engine> -s <set>`.

## P2.1 What to run

| set | lang | what | recs / utts | hours* | licence | acceptance |
|---|---|---|---:|---:|---|---|
| `short-en` / `-de` / `-fr` / `-zh` | each | general short utterances: 150 FLEURS test (one reading per sentence) + 150 Common Voice test (one utt per speaker, 0 down-votes), 1–20 s | 300 each | 0.66 / 0.73 / 0.67 / 0.68 | CC BY 4.0 + CC0 | yes |
| `cmd-en` / `-de` / `-fr` / `-zh` | each | short turns ≤ 6 s: Common Voice test, ≤ 10 words (ZH ≤ 16 chars), questions/exclamations first (EN 40 / DE 41 / FR 17 / ZH 27 questions), at most 2 per speaker, disjoint from `short-*` | 200 each | 0.23 / 0.25 / 0.24 / 0.23 | CC0 | yes, **proxy** (see P2.3) |
| `long-en` | en | dictation: LibriSpeech test-clean, one speaker reading consecutive utterances of one chapter. Text is **LibriSpeech-PC** (cased + punctuated); the original upper-case ref is kept in `text_upper` | 11 rec / 353 utts, 2.0–8.6 min | 0.76 | CC BY 4.0 (audio OpenSLR 12, text OpenSLR 145) | yes |
| `long-de` | de | dictation: VoxPopuli test, one European Parliament speech (one speaker) per recording, segments in original order | 29 rec / 502 utts, 2.0–7.1 min | 1.50 | CC0 | yes |
| `long-fr` | fr | same, VoxPopuli FR | 26 rec / 418 utts, 2.0–4.8 min | 1.28 | CC0 | yes |
| `long-zh` | zh | = `long-fleurs-zh` (same audio): FLEURS cmn test sentences, **multi-speaker**, one gender per recording | 8 rec / 217 utts, 3.0–8.1 min | 0.68 | CC BY 4.0 | yes, with caveat |
| `long-fleurs-{en,de,fr}` | each | same FLEURS design for the other languages (content comparable across languages) | 8 rec / 189–226 utts each | 0.67–0.68 | CC BY 4.0 | yes |
| `long-en-vp` | en | VoxPopuli EN speeches (too few ≥ 2 min speeches for 30 min) | 8 rec / 95 utts, 2.0–2.8 min | 0.32 | CC0 | yes (extra) |
| base `fleurs-de`, `fleurs-fr` | de/fr | full FLEURS test | 862 / 676 | 3.15 / 1.95 | CC BY 4.0 | yes |
| base `cv-de`, `cv-fr` | de/fr | Common Voice 17.0 test, **shard 0 of 8** | 2023 / 2020 | 3.41 / 3.28 | CC0 | yes |
| base `vp-en`, `vp-de`, `vp-fr` | each | full VoxPopuli transcribed test split; `text` = raw_text (cased, punctuated), `text_norm` = normalized_text | 1842 / 1968 / 1742 | 4.93 / 4.92 / 4.90 | CC0 | yes |

\* For `long-*`, hours = audio length including the inserted silences. For all other sets, hours = speech length.

**Phase-1 sets that are acceptance-clean:** `fleurs-en/zh`, `cv-en/zh`, `ls-test-clean/other`, `ascend-test`
(CC BY-SA), `aishell4-*` (CC BY-SA), `smoke-{en,zh}-open`.
**Dev only, not for acceptance:**
- `slurp-test`, `smoke-en`, `noisy-en-*`, `en_*_real` cases (SLURP audio CC BY-NC)
- `wenet-test-*`, `smoke-zh` (WenetSpeech terms, unofficial mirror)
- `seedtts-zh*` (research-only prompts)
- `cmd-synth-*` (synthetic, Kokoro)
- `aishell1-test`: Apache 2.0, but its README says "free for academic use", so BU legal should confirm before acceptance use.

## P2.2 How the long-form (dictation) sets are built

No natural licence-clean long-form set with punctuation and casing was found for all four languages. Every
`long-*` recording is therefore **built** by concatenating utterance wavs with **0.5 s of digital silence**
between them. The manifest marks this with `built: "concat"` and `gap_s: 0.5`.

Manifest layout:
- One manifest line is one recording, with a real `audio` wav (16 kHz mono PCM16) and a `dur`.
- The recording-level `text` is the full reference: utterance texts joined with a space (ZH: no separator), casing and punctuation kept. Score whole-file dictation output against it, with punctuation-aware WER.
- `segments` hold the timed utterances (`start`/`end` inside the wav, `source_audio`), so segment and stream modes of asr_bench also work.
- Recordings are 2–10 min long. Longer speeches/chapters are split at utterance boundaries at ≤ 10 min, and parts shorter than 2 min are dropped.

Per source:
- **EN (LibriSpeech-PC):** the audio is natural consecutive read speech from one speaker. LibriSpeech-PC dropped about 8 % of test-clean utterances during punctuation restoration, so 11 utterances are missing inside the selected chapters (`missing_segs`). Chapters were taken in sha1 order until ≥ 45 min.
- **DE/FR (VoxPopuli):** the audio is real spontaneous-ish parliamentary speech from one speaker. VoxPopuli only kept part of each speech's segments in its test split (index gaps: DE 150, FR 201, `missing_segs`), so some sentences jump in content. The pauses are artificial, not the original ones.
- **ZH (FLEURS):**
  - **Caveat.** FLEURS has no speaker ids, and its sentences are unrelated Wikipedia sentences, so `long-zh` is a multi-speaker sequence of read sentences. It tests long-audio handling, punctuation and drift, but not single-speaker dictation.
  - **Candidates checked for single-speaker ZH long-form:**
    - The Common Voice zh-CN test re-split: max 1.1 min per speaker. Too short.
    - AISHELL-1: single speaker, ~29 min each, but no punctuation and the academic-use caveat.
    - AISHELL-4 / AliMeeting (CC BY-SA, punctuated): multi-talker meetings. AliMeeting headset channels would give real single-speaker long-form conversational ZH (Eval_Ali.tar.gz, 3.4 GB); not downloaded.
  - **Recommendation:** record 10 BU staff dictating 3–5 min each (EN/DE/FR/ZH). That is the only way to get real dictation, with pauses, self-corrections and spoken punctuation.

## P2.3 Command sets: why `cmd-*` is a proxy

No licence-clean corpus of **real** assistant commands exists for DE/FR/ZH:
- SLURP and Speech-MASSIVE are CC BY-NC (-SA). Fluent Speech Commands has an academic licence. KeSpeech is gated.
- **MInDS-14** (CC BY 4.0, real e-banking requests in all 4 languages) was downloaded and **rejected**:
  - Its card lists `machine-generated` among annotation creators.
  - The transcripts look like ASR output, without punctuation and with errors such as "Henry County set up a joint account with my wife".
  - Its audio is 8 kHz telephony, and only 108 DE utterances are ≤ 6 s.
  - The raw data was deleted.

`cmd-*` is therefore real human read speech of command-like **length** (≤ 6 s, ≤ 10 words). It covers latency on
short PTT turns and accuracy on short utterances. It is not command vocabulary, so it has no timers, entities or
imperatives to speak of. For entity coverage in EN/ZH, use the synthetic `cmd-synth-*` (dev only). The command
prompt banks `text/commands_{en,zh}.tsv` (plus the TTS banks below) double as recording scripts.

## P2.4 TTS text sets (phase 2)

| set | lang | items | content | licence |
|---|---|---:|---|---|
| `tts-assistant-de` / `-fr` | de/fr | 100 / 100 | short assistant replies (smart home, timers, weather, calendar, travel, messages), 8 questions, 3 emphasis, 2 lists, 1 long sentence | **written by the team**, free |
| `tts-tn-de` / `-fr` | de/fr | 42 / 42 | normalisation: numbers (DE `74.500` / `0,75`; FR `74 500` / `0,75`; FR 71/97), ordinals (`3.`, `1re`, `22e`), dates (`14.03.2026`, `3. Oktober`, `1er mai`), years, times (`7:45 Uhr`, `7 h 45`, `18:30`), currency € $ £ with cents, %, units (km, km/h, ml, g, m², kW), negative °C, abbreviations (z. B., usw., Dr., Str., Mo.–Fr., ca., M., Mme, bd, p. ex., etc.), acronyms (EU, ICE, TGV, RER), phone, address + postcode, ½ ¾, math, range, score, roman numerals (Ludwig XIV.), e-mail, URL, version, exonyms (Kraków→Krakau/Cracovie), EN loanwords | written by the team |
| `tts-smoke-de` / `-fr` | de/fr | 50 / 50 | 30 assistant + 20 TN (sha1) | — |
| `tts-assistant-{en,zh}`, `tts-tn-{en,zh}`, `tts-long-{en,zh}`, `tts-smoke-{en,zh}` | en/zh | phase 1 (§2) | reused unchanged | ours |

Format notes:
- The sets are in `/srv/llm/benchmarks/speech/tts/<set>.jsonl` and `speech_eval/data/manifests/tts/`. The sources are `text/tts_{de,fr}.tsv`.
- Every item carries `written_by: "team"`.
- `spoken` is one acceptable verbalisation: lower case, no punctuation, DE number words closed, FR keeps hyphens and apostrophes.
- Several TN items have other valid readings, for example DE "null komma fünfundsiebzig", "vierzehnten März", or FR "cinquante kilomètres par heure". Treat a round-trip mismatch on TN as "listen", not as an automatic fail.
- The texts were not checked by a native speaker. Product's panel should review the TN references.

## P2.5 Licences (verified on the source pages, 2026-11-30)

| source | licence | where it is stated |
|---|---|---|
| FLEURS (`google/fleurs`) | CC BY 4.0 | HF card `license: cc-by-4.0` (raw/fleurs/README.md) |
| Common Voice (`fixie-ai/common_voice_17_0` mirror, CV 17.0) | CC0 1.0 | Mozilla Common Voice releases are CC0. The mirror card states no licence, and the official HF repo is now empty because CV moved to the Mozilla Data Collective in Oct 2025, so the provenance is a mirror (as in phase 1) |
| VoxPopuli transcribed data (`facebook/voxpopuli`) | CC0 (EP legal notice for the raw data) | HF card plus GitHub README "VoxPopuli Data: CC0". Their *models/code* are CC BY-NC, but we use neither |
| LibriSpeech (OpenSLR 12) | CC BY 4.0 | OpenSLR page (phase 1) |
| LibriSpeech-PC (OpenSLR 145) | CC BY 4.0 (NVIDIA) | OpenSLR page plus LICENSE.txt in manifests.tar.gz |
| MInDS-14 | CC BY 4.0 | rejected for reference quality, not for its licence |

## P2.6 Scoring note for DE/FR (for `asr`)

asr_bench scores every non-ZH language with Whisper's `EnglishTextNormalizer`, which affects DE/FR in two ways:
- It strips diacritics ("Größe" → "grosse").
- It mangles decimal commas ("3,5" → "35").

This is consistent on both sides, so WER stays comparable across engines. It is lenient on accents, though, and English
number rules don't apply to DE/FR. A `BasicTextNormalizer` path (or a DE/FR number normalizer) is more correct.

## P2.7 Build commands and disk

```sh
nice -n 19 speech_eval/data/fetch.sh fleurs cv voxpopuli librispeech-pc
nice -n 19 uv run speech_eval/data/prepare.py fleurs cv
nice -n 19 uv run speech_eval/data/phase2.py voxpopuli short cmd long
nice -n 19 uv run speech_eval/data/tts_sets.py
```

Disk use under `/srv/llm/benchmarks/speech` is now **51 GB** (cap 60 GB). Phase 2 added:

| item | size |
|---|---|
| raw VoxPopuli test parquets | 2.8 GB |
| raw FLEURS de/fr | 0.9 GB |
| raw CV de/fr | 0.2 GB |
| wavs | ~3.9 GB |

The VoxPopuli raw parquets can be deleted if space is needed, since their audio is extracted.

## P2.8 Gaps

- No real assistant commands in any language. Proxy only (P2.3).
- No single-speaker, punctuated ZH dictation (P2.2).
- Long-form pauses are artificial.
- No far-field or noisy DE/FR. The phase-1 `augment.py` can be pointed at `short-de/fr` if `asr` needs it.
- CV DE/FR is one test shard (~2000 utts each), which is plenty for these sets.
