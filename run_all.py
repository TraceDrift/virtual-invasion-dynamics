#!/usr/bin/env python3
"""Run the VID 4.0 computational modules in theorem order.

The default executes every exact audit and every saved Monte Carlo experiment.
Use --modules for a selected rerun, for example: python3 run_all.py --modules VIII IX
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MODULES = {
    "I": ["toy_model.py", "rational_verify.py"],
    "II": ["memory_model.py"],
    "III": ["closure_model.py"],
    "IV": ["learning_model.py"],
    "V": ["lineage_model.py"],
    "VI": ["unified_cognition_model.py"],
    "VII": ["organizational_lineage_model.py"],
    "VIII": ["coupled_generational_model.py"],
    "IX": ["ix_physical_interface.py"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modules", nargs="+", choices=list(MODULES), default=list(MODULES),
        help="selected modules; default is I through IX in order",
    )
    args = parser.parse_args()
    log_dir = ROOT / "outputs" / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONHASHSEED", "0")

    for module in args.modules:
        for filename in MODULES[module]:
            script = ROOT / "src" / module / filename
            log_path = log_dir / f"{module}_{script.stem}.log"
            started = time.monotonic()
            print(f"[RUN] {module}: {filename}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    [sys.executable, str(script)], cwd=script.parent,
                    stdout=log, stderr=subprocess.STDOUT, env=env,
                )
            elapsed = time.monotonic() - started
            if completed.returncode:
                print(f"[FAIL] {module}: {filename}; see {log_path}", flush=True)
                return completed.returncode
            print(f"[OK] {module}: {filename} ({elapsed:.1f} s)", flush=True)
    print("All selected VID 4.0 computational checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
