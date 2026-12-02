#!/usr/bin/env python3
"""Run this bundle: see README.md here and ../README.md. `run.py --help`."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "_runtime"))
from speechbundle import main  # noqa: E402
sys.exit(main(HERE))
