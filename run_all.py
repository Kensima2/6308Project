#!/usr/bin/env python3
"""Rebuild the unified deliverable from the raw CSV.

Runs the evidence scripts, the final pipeline, the figures, the PDF and the
PPTX in order. Stops at the first failure. From the repository root:

    python run_all.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("bake-off", [sys.executable, "experiments_bakeoff.py", "compare"]),
    ("ablation", [sys.executable, "experiments_bakeoff.py", "ablate",
                  "--family", "lr"]),
    ("calibration", [sys.executable, "experiments_calibration.py"]),
    ("holdout", [sys.executable, "experiments_holdout.py"]),
    ("figures", [sys.executable, "report/make_unified_figures.py"]),
    ("paper", [sys.executable, "report/make_report.py"]),
    ("deck", [sys.executable, "make_presentation.py", "--all"]),
]

for name, cmd in STEPS:
    print(f"\n=== {name} ===", flush=True)
    started = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"=== {name}: {time.perf_counter() - started:.1f}s ===", flush=True)

print("\nAll deliverables rebuilt: artifacts/, report/final_report.pdf, "
      "report/presentation.pptx, report/presentation_10min.pptx")
