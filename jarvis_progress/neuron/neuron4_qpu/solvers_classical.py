#!/usr/bin/env python3
"""Matched classical solvers for the frozen keep/cut QUBO (PREREG budgets)."""
from __future__ import annotations
import json, math, time, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SOLVER_SEED = 42


def qubo_value(x, a, b):
    x = np.asarray(x, dtype=np.float64)
    return float(a @ x + 0.5 * x @ b @ x)


def metrics_from_instance(mask, inst):
    from generate_problem import metrics_for_mask
    candidates = inst["candidates"]
    a = np.array(inst["a"]); b = np.array(inst["b"])
    # structural edges not stored fully — reconstruct placeholder list of correct length
    structural = [(0, 0, "in_project")] * int(inst.get("structural_n", 0))
    byid = {}
    return metrics_for_mask(mask, candidates, a, b, inst.get("questions", []), byid, structural, [])


def brute_force(a, b):
    n = len(a)
    assert n <= 20
    best_Q = float("inf"); best_x = None; n_eval = 0
    for bits in range(1 << n):
        x = [(bits >> i) & 1 for i in range(n)]
        Q = qubo_value(x, a, b); n_eval += 1
        if Q < best_Q - 1e-15 or (abs(Q - best_Q) < 1e-15 and best_x is not None and x < best_x):
            best_Q = Q; best_x = x
        elif best_x is None:
            best_Q = Q; best_x = x
    return best_x, best_Q, n_eval


def simulated_annealing(a, b, seed=SOLVER_SEED):
    n = len(a)
    budget = min(200_000, int(20 * (1 << n) / 32))
    budget = max(budget, 1000)
    restarts = 5
    rng = np.random.default_rng(seed)
    best_x = None; best_Q = float("inf"); n_eval = 0
    per = budget // restarts
    for r in range(restarts):
        x = rng.integers(0, 2, size=n).tolist()
        Q = qubo_value(x, a, b); n_eval += 1
        cur_x, cur_Q = x[:], Q
        T0 = 2.0; T1 = 1e-3
        for t in range(per - 1):
            T = T0 * (T1 / T0) ** (t / max(per - 2, 1))
            i = int(rng.integers(0, n))
            cur_x[i] = 1 - cur_x[i]
            Qn = qubo_value(cur_x, a, b); n_eval += 1
            d = Qn - cur_Q
            if d <= 0 or rng.random() < math.exp(-d / max(T, 1e-12)):
                cur_Q = Qn
            else:
                cur_x[i] = 1 - cur_x[i]
            if cur_Q < best_Q:
                best_Q = cur_Q; best_x = cur_x[:]
    return best_x, best_Q, n_eval, budget


def local_search(a, b, start):
    n = len(a)
    x = list(start)
    Q = qubo_value(x, a, b); n_eval = 1
    improved = True
    while improved:
        improved = False
        for i in range(n):
            x[i] = 1 - x[i]
            Qn = qubo_value(x, a, b); n_eval += 1
            if Qn < Q - 1e-15:
                Q = Qn; improved = True
            else:
                x[i] = 1 - x[i]
    return x, Q, n_eval


def greedy_local(a, b):
    n = len(a)
    starts = [[1] * n, [0] * n]
    best_x = None; best_Q = float("inf"); n_eval = 0
    details = []
    for s in starts:
        x, Q, ne = local_search(a, b, s)
        n_eval += ne
        details.append({"start_sum": sum(s), "Q": Q, "bitstring": "".join(map(str, x))})
        if Q < best_Q:
            best_Q = Q; best_x = x
    return best_x, best_Q, n_eval, details


def random_search(a, b, seed=SOLVER_SEED):
    n = len(a)
    R = min(1000, 1 << n)
    rng = np.random.default_rng(seed + 99)
    best_x = None; best_Q = float("inf")
    for _ in range(R):
        x = rng.integers(0, 2, size=n).tolist()
        Q = qubo_value(x, a, b)
        if Q < best_Q:
            best_Q = Q; best_x = x
    return best_x, best_Q, R


def run(instance_path: Path):
    inst = json.loads(Path(instance_path).read_text())
    a = np.array(inst["a"], dtype=np.float64)
    b = np.array(inst["b"], dtype=np.float64)
    out = {"instance": str(instance_path), "pilot": inst["pilot"], "n": inst["n"], "solvers": {}}

    t0 = time.time()
    x, Q, ne = brute_force(a, b)
    out["solvers"]["brute_force"] = {
        "bitstring": "".join(map(str, x)), "qubo_Q": Q, "n_eval": ne,
        "wall_s": time.time() - t0, "metrics": metrics_from_instance(x, inst),
    }

    t0 = time.time()
    x, Q, ne, budget = simulated_annealing(a, b)
    out["solvers"]["simulated_annealing"] = {
        "bitstring": "".join(map(str, x)), "qubo_Q": Q, "n_eval": ne, "budget": budget,
        "wall_s": time.time() - t0, "metrics": metrics_from_instance(x, inst),
    }

    t0 = time.time()
    x, Q, ne, details = greedy_local(a, b)
    out["solvers"]["greedy_local"] = {
        "bitstring": "".join(map(str, x)), "qubo_Q": Q, "n_eval": ne, "details": details,
        "wall_s": time.time() - t0, "metrics": metrics_from_instance(x, inst),
    }

    t0 = time.time()
    x, Q, ne = random_search(a, b)
    out["solvers"]["random"] = {
        "bitstring": "".join(map(str, x)), "qubo_Q": Q, "n_eval": ne,
        "wall_s": time.time() - t0, "metrics": metrics_from_instance(x, inst),
    }

    out_path = ROOT / "results" / f"classical_{Path(instance_path).stem}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "metrics"} | {"objective_score": v["metrics"]["objective_score"], "boundary_accuracy": v["metrics"]["boundary_accuracy"], "cwr": v["metrics"]["confident_wrong_rate"], "coverage": v["metrics"]["coverage"], "storage": v["metrics"]["storage_cost_bytes"]} for k, v in out["solvers"].items()}, indent=2))
    print("wrote", out_path)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    args = ap.parse_args()
    run(Path(args.instance))
