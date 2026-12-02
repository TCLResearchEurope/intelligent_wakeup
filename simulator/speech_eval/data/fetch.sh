#!/usr/bin/env bash
# Download raw source archives for the speech test sets into $SPEECH_DATA/raw/<source>/ (each source
# in its own directory; contents are treated as untrusted data and only read by prepare.py).
#   speech_eval/data/fetch.sh <source> [...]     sources: see the case list below
# Resumable. Runs at nice 19. OpenSLR files go through aibox-speech-bench's pget.py (parallel ranges).
set -euo pipefail
ROOT=${SPEECH_DATA:-/srv/llm/benchmarks/speech}
RAW=$ROOT/raw
HF=https://huggingface.co/datasets
PGET=${PGET:-/home/tcl/projects/aibox-speech-bench/asr_bench/pget.py}
renice -n 19 $$ >/dev/null 2>&1 || true

fetch() {   # url dest   (plain resumable curl)
  mkdir -p "$(dirname "$2")"
  [[ -f "$2" && ! -f "$2.part" ]] && { echo "have  $2"; return; }
  echo "get   $1"
  touch "$2.part"
  curl -fsSL --retry 10 --retry-delay 5 -C - -o "$2.dl" "$1"
  mv "$2.dl" "$2"; rm -f "$2.part"
}
pfetch() {  # dest url [url...]   (parallel ranged download, for throttled mirrors)
  local dest=$1; shift
  mkdir -p "$(dirname "$dest")"
  [[ -f "$dest" && ! -f "$dest.pget" ]] && { echo "have  $dest"; return; }
  echo "pget  $1"
  python3 -I "$PGET" "$dest" "$@" -n "${PGET_CONN:-16}"
  rm -f "$dest.pget"
}
openslr() { # id file dest
  pfetch "$3" "https://www.openslr.org/resources/$1/$2" "https://openslr.trmal.net/resources/$1/$2" \
              "https://openslr.elda.org/resources/$1/$2"
}

for src in "$@"; do case $src in
  fleurs)          # google/fleurs, CC BY 4.0
    for l in en_us cmn_hans_cn de_de fr_fr; do
      fetch "$HF/google/fleurs/resolve/main/data/$l/test.tsv" "$RAW/fleurs/$l/test.tsv"
      fetch "$HF/google/fleurs/resolve/main/data/$l/audio/test.tar.gz" "$RAW/fleurs/$l/test.tar.gz"
    done
    fetch "$HF/google/fleurs/resolve/main/README.md" "$RAW/fleurs/README.md" ;;
  librispeech)     # openslr/librispeech_asr (OpenSLR 12), CC BY 4.0
    fetch "$HF/openslr/librispeech_asr/resolve/main/clean/test/0000.parquet" "$RAW/librispeech/test-clean.parquet"
    fetch "$HF/openslr/librispeech_asr/resolve/main/other/test/0000.parquet" "$RAW/librispeech/test-other.parquet" ;;
  aishell1)        # AISHELL-1 test split (7176 utts, 20 speakers), parquet mirror AudioLLMs/aishell_1_zh_test; Apache-2.0 (OpenSLR 33)
    for i in 0 1 2; do fetch "$HF/AudioLLMs/aishell_1_zh_test/resolve/main/data/test-0000$i-of-00003.parquet" "$RAW/aishell1/test-$i.parquet"; done
    fetch "$HF/AISHELL/AISHELL-1/resolve/main/data_aishell/transcript/aishell_transcript_v0.8.txt" "$RAW/aishell1/aishell_transcript_v0.8.txt" ;;
  wenetspeech)     # WenetSpeech test_net + test_meeting, parquet mirror TwinkStart/WenetSpeech (official: wenet-e2e/wenetspeech, gated, non-commercial terms)
    fetch "$HF/TwinkStart/WenetSpeech/resolve/main/data/test_meeting-00000-of-00001.parquet" "$RAW/wenetspeech/test_meeting-0.parquet"
    for i in 0 1; do fetch "$HF/TwinkStart/WenetSpeech/resolve/main/data/test_net-0000$i-of-00002.parquet" "$RAW/wenetspeech/test_net-$i.parquet"; done ;;
  cv)              # Common Voice (CC0-1.0): EN 17.0 test shard 0/19 (fixie-ai mirror); zh-CN 21.0 re-split test (keeve101 mirror)
    fetch "$HF/fixie-ai/common_voice_17_0/resolve/main/en/test-00000-of-00019.parquet" "$RAW/cv/en-test-0.parquet"
    fetch "$HF/keeve101/common-voice-21.0-2025-03-14-zh-CN-split/resolve/main/data/test-00000-of-00001.parquet" "$RAW/cv/zh-CN-test.parquet"
    for l in de fr; do fetch "$HF/fixie-ai/common_voice_17_0/resolve/main/$l/test-00000-of-00008.parquet" "$RAW/cv/$l-test-0.parquet"; done ;;
  voxpopuli)       # VoxPopuli transcribed test split (facebook/voxpopuli parquet), CC0 (EP legal notice for raw data)
    for l in en de fr; do fetch "$HF/facebook/voxpopuli/resolve/main/$l/test-00000-of-00001.parquet" "$RAW/voxpopuli/$l-test.parquet"; done
    fetch "$HF/facebook/voxpopuli/resolve/main/README.md" "$RAW/voxpopuli/README.md" ;;
  librispeech-pc)  # LibriSpeech-PC (OpenSLR 145) punctuated + cased LibriSpeech manifests, CC BY 4.0 (NVIDIA); json only
    openslr 145 manifests.tar.gz "$RAW/librispeech-pc/manifests.tar.gz"
    python3 -I -c 'import sys,tarfile; t=tarfile.open(sys.argv[1]); t.extractall(sys.argv[2], members=[m for m in t.getmembers() if m.name.startswith(("test-","LICENSE","README"))], filter="data")' \
      "$RAW/librispeech-pc/manifests.tar.gz" "$RAW/librispeech-pc/x" ;;
  slurp)           # SLURP test (real recordings), parquet mirror marcel-gohsen/slurp; CC BY 4.0
    for i in 0 1; do fetch "$HF/marcel-gohsen/slurp/resolve/main/data/test-0000$i-of-00002.parquet" "$RAW/slurp/test-$i.parquet"; done ;;
  seedtts)         # Seed-TTS-eval test set (BytedanceSpeech/seed-tts-eval), mirror yuekai/seed_tts_eval
    fetch "$HF/yuekai/seed_tts_eval/resolve/main/seedtts_testset.tar" "$RAW/seedtts/seedtts_testset.tar" ;;
  musan)           # MUSAN (OpenSLR 17), CC BY 4.0 / public domain mix
    openslr 17 musan.tar.gz "$RAW/musan/musan.tar.gz" ;;
  rirs)            # RIRS_NOISES (OpenSLR 28), Apache-2.0
    openslr 28 rirs_noises.zip "$RAW/rirs/rirs_noises.zip" ;;
  ascend)          # ASCEND EN/ZH code-switching conversational speech (HKUST/CAiRE), CC BY-SA 4.0
    fetch "$HF/CAiRE/ASCEND/resolve/main/main/test-00000-of-00001.parquet" "$RAW/ascend/test.parquet"
    fetch "$HF/CAiRE/ASCEND/resolve/main/README.md" "$RAW/ascend/README.md" ;;
  aishell4)        # AISHELL-4 test (20 meeting sessions, 8-ch array, flac + TextGrid), HF AISHELL/AISHELL-4; CC BY-SA 4.0 (OpenSLR 111)
    for f in $(curl -fs "https://huggingface.co/api/datasets/AISHELL/AISHELL-4/tree/main/test?recursive=true" \
               | python3 -I -c 'import json,sys;[print(x["path"]) for x in json.load(sys.stdin) if x["type"]=="file" and x["path"].endswith((".flac",".TextGrid"))]'); do
      fetch "$HF/AISHELL/AISHELL-4/resolve/main/$f" "$RAW/aishell4/${f#test/}"
    done ;;
  *) echo "unknown source $src"; exit 1 ;;
esac; done
echo "fetch done: $*"
