# Speech model bundles (CPU, offline, English)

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

## Manifest (format `iwsim-speech-bundle/1`)
`name, task (asr|tts), language, model, quant, weights_dir, source_url, upstream_url, licence {spdx, attribution,
components[], runtime_note?}, runtime {engine, python, packages{}, device, config}, recommended_threads, input,
output, selftest {input, expect_contains?}, metrics [{name, value, unit, condition, source}], files [{path, size,
sha256}], size_mib, build {sources[{src,dst}]}`. In `runtime.config` a string starting with `@` is a path inside
the weights dir. Engines: `sherpa-offline-asr` (any sherpa-onnx OfflineRecognizer factory) and `kokoro-onnx`.

Metric `source` paths (`reports/speech/data/...`) refer to the measurements in the aibox-sim repo.

## Bundles

| bundle | task | model | notes |
|---|---|---|---|
| `asr-multi-parakeet-tdt-0.6b-v3-int8` | ASR | NVIDIA Parakeet-TDT 0.6B v3 (sherpa-onnx, int8), Silero VAD for long audio | multilingual model, used for English here; CC-BY-4.0 |
| `tts-en-kokoro-82m-v1.0-int8` | TTS | Kokoro-82M v1.0 (kokoro-onnx, int8), voice `af_heart`, espeak-ng G2P | 24 kHz; Apache-2.0 (espeak-ng: GPL-3.0, separate library) |

Details, metrics and licences: each bundle's `README.md` and `manifest.json`.
