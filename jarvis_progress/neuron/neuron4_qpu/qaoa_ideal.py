#!/usr/bin/env python3
"""Ideal QAOA (local Aer/statevector) for frozen keep/cut Ising — no IBM jobs.

Builds an explicit RZ/RZZ/RX QAOA circuit (no dense PauliEvolution matrices).
"""
from __future__ import annotations
import json, time, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def qubo_value(x, a, b):
    x = np.asarray(x, dtype=np.float64)
    return float(a @ x + 0.5 * x @ b @ x)


def build_qaoa_circuit(n, h, J, gammas, betas):
    """Cost: sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j; mixer: sum X_i."""
    from qiskit import QuantumCircuit
    p = len(gammas)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for layer in range(p):
        g = float(gammas[layer]); beta = float(betas[layer])
        for i in range(n):
            if abs(h[i]) > 1e-15:
                qc.rz(2 * g * float(h[i]), i)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(J[i, j]) > 1e-15:
                    qc.rzz(2 * g * float(J[i, j]), i, j)
        for i in range(n):
            qc.rx(2 * beta, i)
    return qc


def statevector_probs(qc):
    from qiskit.quantum_info import Statevector
    # Decompose custom gates so evolution stays sparse
    try:
        from qiskit import transpile
        qc2 = transpile(qc, basis_gates=["u", "cx", "rz", "sx", "x", "h", "rx", "rzz"])
    except Exception:
        qc2 = qc.decompose(reps=2)
    sv = Statevector.from_instruction(qc2)
    return {k: float(v) for k, v in sv.probabilities_dict().items() if v > 1e-18}, sv


def bitstring_to_x(bits, n):
    """Qiskit probabilities_dict: key is little-endian with qubit 0 on the right."""
    s = bits.zfill(n)
    return [int(s[n - 1 - i]) for i in range(n)]


def energy_stats(probs, a, b, n):
    best_Q = float("inf"); best_x = None; exp = 0.0
    for bits, pr in probs.items():
        x = bitstring_to_x(bits, n)
        Q = qubo_value(x, a, b)
        exp += pr * Q
        if Q < best_Q - 1e-15 or (abs(Q - best_Q) < 1e-15 and (best_x is None or x < best_x)):
            best_Q = Q
            best_x = x
    return exp, best_x, best_Q


def ising_expectation_sv(sv, h, J):
    """<H> via Pauli Z expectations on statevector (fast check)."""
    from qiskit.quantum_info import SparsePauliOp, Statevector
    n = len(h)
    # Use QUBO path via probs instead for consistency with reported Q
    return None


def optimize_qaoa(h, J, a, b, p, maxiter=80, seed=42):
    from scipy.optimize import minimize
    n = len(h)
    rng = np.random.default_rng(seed + p)
    cache = {}

    def objective(theta):
        key = tuple(np.round(theta, 8))
        if key in cache:
            return cache[key]
        gammas = theta[:p]; betas = theta[p:]
        qc = build_qaoa_circuit(n, h, J, gammas, betas)
        probs, _ = statevector_probs(qc)
        exp, _, _ = energy_stats(probs, a, b, n)
        cache[key] = float(exp)
        return float(exp)

    # A few random starts; keep best COBYLA
    starts = [np.concatenate([
        rng.uniform(0, 2 * np.pi, size=p),
        rng.uniform(0, np.pi, size=p),
    ]) for _ in range(3)]
    # deterministic warm start near known good scale
    starts.append(np.array([0.4] * p + [0.8] * p, dtype=float))

    best_res = None; best_fun = float("inf"); hist = []
    for theta0 in starts:
        def cb(th, hist=hist):
            hist.append(float(objective(th)))
        res = minimize(objective, theta0, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 0.4})
        if res.fun < best_fun:
            best_fun = float(res.fun); best_res = res

    gammas = best_res.x[:p]; betas = best_res.x[p:]
    qc = build_qaoa_circuit(n, h, J, gammas, betas)
    probs, sv = statevector_probs(qc)
    exp, best_x, best_Q = energy_stats(probs, a, b, n)

    keys = list(probs.keys())
    pvals = np.array([probs[k] for k in keys], dtype=np.float64)
    pvals = pvals / pvals.sum()
    rng2 = np.random.default_rng(seed + 100 + p)
    draws = rng2.choice(len(keys), size=4096, p=pvals)
    sample_best_Q = float("inf"); sample_best_x = None
    for idx in draws:
        x = bitstring_to_x(keys[idx], n)
        Q = qubo_value(x, a, b)
        if Q < sample_best_Q - 1e-15 or (abs(Q - sample_best_Q) < 1e-15 and (sample_best_x is None or x < sample_best_x)):
            sample_best_Q = Q; sample_best_x = x

    # depth after transpile-ish decompose
    qc_d = qc.decompose(reps=3)
    return {
        "p": p,
        "success": bool(best_res.success),
        "nfev": int(best_res.nfev),
        "n_restarts": len(starts),
        "gammas": gammas.tolist(),
        "betas": betas.tolist(),
        "exp_Q": float(exp),
        "best_bitstring_sv": "".join(map(str, best_x)),
        "best_Q_sv": float(best_Q),
        "best_bitstring_shots4096": "".join(map(str, sample_best_x)),
        "best_Q_shots4096": float(sample_best_Q),
        "hist_len": len(hist),
        "circuit_depth_logical": int(qc.depth()),
        "circuit_depth_decomposed": int(qc_d.depth()),
        "n_qubits": n,
        "n_params": 2 * p,
        "n_2q_rzz": int(sum(1 for i in range(n) for j in range(i+1,n) if abs(J[i,j])>1e-15) * p),
    }


def hardware_estimate(n, p, n_rzz_per_layer, shots=4096, n_circuits=1):
    """Estimate only — no submit. Must be ≤40s and leave ≥90s of 345s."""
    ecr_s = 660e-9
    sx_s = 60e-9
    # each RZZ ~ 2 ECR + single-qubit; mixer RX ~ 1 SX-equivalent
    layer_2q = n_rzz_per_layer * 2 * ecr_s
    layer_1q = (n + n) * sx_s  # approx RZ+RX
    circ_s = p * (layer_2q + layer_1q) + 80e-6  # readout pad
    qpu_raw = shots * circ_s * n_circuits
    # Prior jobs on this account burned ~5–39s; use pessimistic floor for gate
    est = qpu_raw + 3.0  # scheduling/init overhead charged to usage in practice varies
    est_pessimistic = max(est, 5.0 * p, shots / 4096 * (6.0 + 2.0 * p))
    balance = 345.0
    reserve = 90.0
    cap = 40.0
    ok = (est_pessimistic <= cap) and (balance - est_pessimistic >= reserve)
    return {
        "n_qubits": n,
        "p": p,
        "shots": shots,
        "n_circuits": n_circuits,
        "n_rzz_per_layer": n_rzz_per_layer,
        "est_circuit_s": circ_s,
        "est_qpu_seconds": round(est, 3),
        "est_pessimistic_seconds": round(est_pessimistic, 3),
        "cap_seconds": cap,
        "balance_seconds": balance,
        "reserve_required": reserve,
        "passes_gate": bool(ok),
        "backend_preference": "least-busy backend with ≥n qubits at submit time",
        "submit": False,
        "note": "Estimate only. No IBM job submitted. Token never loaded or printed.",
    }


def run(instance_path: Path):
    import sys
    sys.path.insert(0, str(ROOT))
    from solvers_classical import metrics_from_instance

    inst = json.loads(Path(instance_path).read_text())
    a = np.array(inst["a"]); b = np.array(inst["b"])
    h = np.array(inst["ising_h"]); J = np.array(inst["ising_J"])
    n = inst["n"]
    n_rzz = sum(1 for i in range(n) for j in range(i + 1, n) if abs(J[i, j]) > 1e-15)
    out = {"instance": str(instance_path), "pilot": inst["pilot"], "n": n, "qaoa": {}, "hardware_plan": {}}

    for p in (1, 2):
        print(f"Optimizing QAOA p={p} ...", flush=True)
        t0 = time.time()
        r = optimize_qaoa(h, J, a, b, p=p, maxiter=60, seed=42)
        r["wall_s"] = time.time() - t0
        x = [int(c) for c in r["best_bitstring_shots4096"]]
        r["metrics"] = metrics_from_instance(x, inst)
        x2 = [int(c) for c in r["best_bitstring_sv"]]
        r["metrics_sv"] = metrics_from_instance(x2, inst)
        out["qaoa"][f"p{p}"] = r
        out["hardware_plan"][f"p{p}"] = hardware_estimate(n, p, n_rzz)
        print(f"  p={p} done in {r['wall_s']:.1f}s  Q_sv={r['best_Q_sv']:.4f} Q_shots={r['best_Q_shots4096']:.4f}", flush=True)

    out_path = ROOT / "results" / f"qaoa_{Path(instance_path).stem}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))

    summary = {}
    for k, v in out["qaoa"].items():
        summary[k] = {
            "Q_shots": v["best_Q_shots4096"],
            "Q_sv": v["best_Q_sv"],
            "obj": v["metrics"]["objective_score"],
            "boundary_acc": v["metrics"]["boundary_accuracy"],
            "cwr": v["metrics"]["confident_wrong_rate"],
            "coverage": v["metrics"]["coverage"],
            "storage": v["metrics"]["storage_cost_bytes"],
            "depth_logical": v["circuit_depth_logical"],
            "depth_decomp": v["circuit_depth_decomposed"],
            "wall_s": v["wall_s"],
        }
    print(json.dumps({"qaoa": summary, "hardware_plan": out["hardware_plan"]}, indent=2))
    print("wrote", out_path)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    args = ap.parse_args()
    run(Path(args.instance))
