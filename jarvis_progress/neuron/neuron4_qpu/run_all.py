#!/usr/bin/env python3
"""Generate pilot instance (if needed) + classical + ideal QAOA. Never submits IBM jobs."""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "bin" / "python"
if not PY.exists():
    PY = Path(sys.executable)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="neuron3_e", choices=["neuron3_e", "neuron4"])
    ap.add_argument("--edges", default=None)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()
    if not args.skip_gen:
        cmd = [str(PY), str(ROOT / "generate_problem.py"), "--source", args.source, "--n", str(args.n)]
        if args.edges:
            cmd += ["--edges", args.edges]
        subprocess.check_call(cmd, cwd=ROOT)
    inst = next(sorted((ROOT / "problems").glob("instance_*.json")))
    subprocess.check_call([str(PY), str(ROOT / "solvers_classical.py"), str(inst)], cwd=ROOT)
    subprocess.check_call([str(PY), str(ROOT / "qaoa_ideal.py"), str(inst)], cwd=ROOT)
    print("Done. See RESULTS.md / results/. No IBM job submitted.")

if __name__ == "__main__":
    main()
