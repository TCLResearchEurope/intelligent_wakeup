"""asr_bench CLI with mlq's extra engines (tcpp = transcribe.cpp GGUF, flm = FastFlowLM NPU) registered.

Run from the aibox-speech-bench checkout so its venv/harness is used:
  cd ~/projects/aibox-speech-bench
  uv run python ../intelligent_wakeup-sim/speech_eval/quant/asr_run.py run -e tcpp \
      --model /srv/llm/models/parakeet-tdt-0.6b-v2/gguf/parakeet-tdt-0.6b-v2-Q8_0.gguf \
      --provider cpu --threads 8 -s <set> --tag q8_0-cpu8 --condition idle
Everything else (sets, modes, scoring, summary.json under runs/) is asr_bench's.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("IWSIM_BENCH", str(HERE.parents[2] / "aibox-speech-bench")))

from asr_bench import __main__ as cli  # noqa: E402
from asr_bench import engines  # noqa: E402
from engines_mlq import EXTRA  # noqa: E402

engines.ENGINES.update(EXTRA)

if __name__ == "__main__":
    cli.main()
