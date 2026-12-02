# Speech model bundles (Intelligent Wakeup Sim, CPU, offline)

Owner: devops. One directory per bundle, named `<task>-<lang>-<model>-<quant>`:

```
deliverables/speech-models/<name>/      (in git)
    manifest.json   what it is, where it came from, licence, sha256 of every weight file, runtime, metrics
    run.py          stable CLI (shim to _runtime/speechbundle.py)
    README.md       how to run, key numbers, caveats
/srv/llm/speech-bundles/<name>/          (weights, not in git; copy of manifest.json inside)
```

## Interface (identical for every bundle of a task)

```sh
P=.venv/bin/python                        # any Python >= 3.10 with the packages in manifest runtime.packages
# ASR: wav -> text (any sample rate / channels; resampled to 16 kHz mono)
$P <bundle>/run.py in.wav [more.wav ...]           # one line of text per file
$P <bundle>/run.py --long --partials talk.wav      # dictation: Silero-VAD chunks (<= max_segment_s), each chunk's
                                                   # text on stderr as "PARTIAL [t0-t1] ..." while it runs
$P <bundle>/run.py --json in.wav                   # {"file","text","audio_s","decode_s","rtf","segments"}
$P <bundle>/run.py --stdin < list.txt              # keep the model loaded, one wav path per line
# TTS: text -> wav
$P <bundle>/run.py -o out.wav "Text to speak."     # sentence by sentence; --json reports ttfa_s/synth_s/rtf
$P <bundle>/run.py --stdin -o outdir/ < lines.txt  # one wav per line (0000.wav, ...)
# common
--threads N (default = manifest recommended_threads)   --weights DIR   --print-markers (READY/TEXT/AUDIO on stderr)
$P <bundle>/run.py --info      # manifest summary          $P <bundle>/run.py --verify   # sha256 of all weights
```

Audio longer than `max_segment_s` (30 s) is always VAD-chunked, even without `--long` — feeding minutes of audio
into one offline decode makes memory grow with the length.

Weights location: `--weights DIR` > `$SPEECH_BUNDLES_ROOT/<name>` > manifest `weights_dir`.

## Tools
| tool | what |
|---|---|
| `scripts/speech/make_bundle.py <bundle dir>` | assemble weights from manifest `build.sources` into `weights_dir`, fill `files` (sha256 + size), write run.py; `--verify` / `--verify-all` re-hash |
| `deliverables/speech-models/offline_check.sh <name>` | selftest under strace with offline env, dead proxy, empty HOME: PASS = no AF_INET socket, no non-loopback connect, no file opened outside weights/env/repo. Output `reports/speech/data/devops/bundles/<name>/offline/` |
| `scripts/speech/loadtime.py` + `scripts/speech/evict.py` | cold (page cache evicted) / warm load time, first result, peak RSS. See `reports/speech/05-platform-ops.md` |

## Manifest (format `iwsim-speech-bundle/1`)
`name, task (asr|tts), language, model, quant, weights_dir, source_url, upstream_url, licence {spdx, attribution,
components[], runtime_note?}, runtime {engine, python, packages{}, device, config}, recommended_threads, input,
output, selftest {input, expect_contains?}, metrics [{name, value, unit, condition, source}], files [{path, size,
sha256}], size_mib, build {sources[{src,dst}]}`. In `runtime.config` a string starting with `@` is a path inside
the weights dir. Engines: `sherpa-offline-asr` (any sherpa-onnx OfflineRecognizer factory), `kokoro-onnx`, `kittenml` (KittenTTS 2), `piper15` (Piper 1.5 voices),
`sherpa-offline-tts` (kokoro / vits / matcha / kitten model configs).

Every metric's `source` points at raw data in this repo (`reports/speech/data/...`).

## Bundles
See the table in `reports/speech/05-platform-ops.md` §6 (kept there with the measured numbers).
