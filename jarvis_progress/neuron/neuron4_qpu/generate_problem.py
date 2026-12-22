#!/usr/bin/env python3
"""Build a frozen keep/cut QUBO from boundary-aware memory outputs.

Pilot: NEURON-3 E_boundary (rebuild edges via neuron3 code, read-only).
Later: --source neuron4 --edges PATH with exported edges/facts/questions.

Does not modify neuron3/neuron4/frozen. Writes only under neuron4_qpu/.
"""
from __future__ import annotations
import argparse, json, hashlib, pickle, sys, random
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
PROB = ROOT / "problems"
PROB.mkdir(exist_ok=True)

INSTANCE_SEED = 20261105
N_VARS = 16  # in [10, 20]
LAMBDA_S = 0.05
MINI_EVAL_MAX = 80

# Frozen linear costs of KEEP (PREREG)
A_TYPE = {
    "unrelated_similar": 3.0,
    "uncertain_source": 1.5,
    "proposed": 0.5,
    "supported": -2.0,
    "supersedes": -2.0,
    "contradicts": -1.0,
}
GOLD_KEEP = {"supported", "supersedes", "contradicts"}
GOLD_CUT = {"unrelated_similar", "uncertain_source", "proposed"}
STRUCTURAL = {"in_project", "has_fact", "same_row"}
CANDIDATE_TYPES = set(A_TYPE.keys())


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_neuron3_pilot():
    """Import neuron3 builders without writing to its tree."""
    import importlib.util, os, re, types, sys
    # Stub model.memory_rag.tokenize so importing run_neuron3 does not pull torch.
    if "model.memory_rag" not in sys.modules:
        pkg = types.ModuleType("model")
        rag = types.ModuleType("model.memory_rag")
        rag.tokenize = lambda s: re.findall(r"[a-z0-9_+\-./]+", s.lower())
        sys.modules["model"] = pkg
        sys.modules["model.memory_rag"] = rag
    n3 = Path("/workspace/jarvis/neuron/neuron3/run_neuron3.py")
    spec = importlib.util.spec_from_file_location("n3_run_readonly", n3)
    mod = importlib.util.module_from_spec(spec)
    os.environ.setdefault("N3_NSEEDS", "1")
    spec.loader.exec_module(mod)
    print("Building NEURON-3 corpus (read-only pilot extract)...", flush=True)
    _files, memories, facts = mod.build_corpus()
    edges_A = mod.build_edges(facts)
    edges_E = mod.type_edges_E(facts, edges_A)
    return mod, memories, facts, edges_E


def fact_meta(facts):
    byid = {f["id"]: f for f in facts}
    return byid


def select_candidates(edges_E, byid, n=N_VARS, seed=INSTANCE_SEED):
    """Type-balanced sample with preference for mixed groups (nonzero b_ij)."""
    rng = random.Random(seed)
    cand = []
    for a, b, typ in edges_E:
        if typ not in CANDIDATE_TYPES:
            continue
        # need at least one fact id
        fa = byid.get(a) if isinstance(a, int) else None
        fb = byid.get(b) if isinstance(b, int) else None
        if fa is None and fb is None:
            continue
        fref = fa or fb
        other = fb if fa is not None else fa
        cand.append({
            "a": a, "b": b, "type": typ,
            "entity": fref["entity"], "attr": fref["attr"],
            "project": fref["project"],
            "value_a": (fa or {}).get("value") if fa else None,
            "value_b": (fb or {}).get("value") if fb else None,
            "uncertain_a": bool((fa or {}).get("uncertain")),
            "uncertain_b": bool((fb or {}).get("uncertain")),
        })
    seen = set(); uniq = []
    for e in cand:
        key = (str(e["a"]), str(e["b"]), e["type"])
        if key in seen:
            continue
        seen.add(key); uniq.append(e)
    by_t = defaultdict(list)
    for e in uniq:
        by_t[e["type"]].append(e)
    groups = defaultdict(list)
    for e in uniq:
        groups[(e["entity"], e["attr"], e["project"])].append(e)

    chosen = []; keys = set()
    def add(e):
        key = (str(e["a"]), str(e["b"]), e["type"])
        if key in keys or len(chosen) >= n:
            return False
        chosen.append(e); keys.add(key); return True

    # 1) at least 2 of each type when available (or 1)
    for typ in sorted(CANDIDATE_TYPES):
        pool = by_t.get(typ, [])[:]; rng.shuffle(pool)
        want = 2 if len(pool) >= 2 else (1 if pool else 0)
        for e in pool:
            if want <= 0 or len(chosen) >= n: break
            if add(e): want -= 1

    # 2) fill from mixed-type groups (creates quadratic terms)
    mixed = [g for g in groups.values() if len({e["type"] for e in g}) > 1]
    rng.shuffle(mixed)
    for g in mixed:
        if len(chosen) >= n: break
        gg = g[:]; rng.shuffle(gg)
        for e in gg:
            if len(chosen) >= n: break
            add(e)

    # 3) fill remainder
    pool = uniq[:]; rng.shuffle(pool)
    for e in pool:
        if len(chosen) >= n: break
        add(e)

    chosen = chosen[:n]
    for i, e in enumerate(chosen):
        e["var"] = i
        e["gold_keep"] = 1 if e["type"] in GOLD_KEEP else 0
    return chosen



def build_qubo(candidates):
    n = len(candidates)
    a = np.zeros(n, dtype=np.float64)
    b = np.zeros((n, n), dtype=np.float64)
    for i, e in enumerate(candidates):
        a[i] = A_TYPE.get(e["type"], 0.0) + LAMBDA_S
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = candidates[i], candidates[j]
            same_group = (ei["entity"] == ej["entity"] and ei["attr"] == ej["attr"]
                          and ei["project"] == ej["project"])
            bij = 0.0
            if same_group:
                va = [ei.get("value_a"), ei.get("value_b"), ej.get("value_a"), ej.get("value_b")]
                present = [v for v in va if v is not None]
                vals_differ = len(set(present)) > 1 if present else False
                if vals_differ and ei["type"] in ("supported", "proposed") and ej["type"] in ("supported", "proposed"):
                    bij += 2.5
                if {ei["type"], ej["type"]} == {"supersedes", "supported"}:
                    bij += -1.0
                if {ei["type"], ej["type"]} == {"contradicts", "supported"} and vals_differ:
                    bij += -0.5
                # contradicts + unrelated_similar in same group: prefer not keeping distractor with conflict signal
                if {ei["type"], ej["type"]} == {"contradicts", "unrelated_similar"}:
                    bij += 1.5
                if {ei["type"], ej["type"]} == {"supported", "unrelated_similar"}:
                    bij += 2.0
                if {ei["type"], ej["type"]} == {"uncertain_source", "supported"}:
                    bij += 1.0
            if ei["type"] == "unrelated_similar" and ej["type"] == "unrelated_similar":
                share = {ei["a"], ei["b"]} & {ej["a"], ej["b"]}
                if share:
                    bij += 1.0
            b[i, j] = bij
            b[j, i] = bij
    return a, b


def qubo_value(x, a, b):
    x = np.asarray(x, dtype=np.float64)
    return float(a @ x + 0.5 * x @ b @ x)  # 0.5 because b is symmetric full


def to_ising(a, b):
    """Q(x)=a·x + sum_{i<j} b_ij x_i x_j with x=(z+1)/2 -> H(z)=const + h·z + z J z.
    Return h, J (upper triangle used), const."""
    n = len(a)
    # Expand: x_i x_j = (z_i+1)(z_j+1)/4 = (z_i z_j + z_i + z_j + 1)/4
    # x_i = (z_i+1)/2
    h = np.zeros(n)
    J = np.zeros((n, n))
    const = 0.0
    for i in range(n):
        const += a[i] / 2.0
        h[i] += a[i] / 2.0
    for i in range(n):
        for j in range(i + 1, n):
            bij = b[i, j]
            const += bij / 4.0
            h[i] += bij / 4.0
            h[j] += bij / 4.0
            J[i, j] = bij / 4.0
            J[j, i] = bij / 4.0
    return h, J, const


def pick_mini_eval(mod, memories, facts, seed=INSTANCE_SEED, cap=MINI_EVAL_MAX):
    """Reuse neuron3 question builder lightly: take seed-0 style questions if available
    from per_question.jsonl (read-only), else synthesize none and leave empty."""
    pq = Path("/workspace/jarvis/neuron/neuron3/results/per_question.jsonl")
    questions = []
    if pq.exists():
        with pq.open() as f:
            for line in f:
                o = json.loads(line)
                if o.get("seed") != 0:
                    continue
                questions.append({
                    "qid": o["qid"], "kind": o["kind"], "question": o["question"],
                    "gold": o["gold"], "cluster": o.get("cluster"),
                    "E_boundary_ref": o.get("E_boundary"),
                })
                if len(questions) >= cap:
                    break
    return questions


def storage_bytes(candidates, mask, structural_edges):
    kept = [candidates[i] for i in range(len(candidates)) if mask[i] == 1]
    payload = {
        "kept_candidates": [(e["a"], e["b"], e["type"]) for e in kept],
        "structural": structural_edges[:50],  # count full list separately
    }
    # Full structural count for fair storage: all structural + kept candidates
    full = structural_edges + [(e["a"], e["b"], e["type"]) for e in kept]
    return len(pickle.dumps(full))


def lightweight_eval(candidates, mask, questions, byid, edges_E_all):
    """Approximate coverage / confident-wrong using NEURON-3 E reference outcomes
    plus mask agreement on edges touching the question's cluster when possible.

    Honest limitation (logged): full Graph.retrieve replay needs full memories;
    for the pilot we combine (a) reference E outcomes from the frozen jsonl with
    (b) a penalty if the mask KEPT any unrelated_similar or CUT a contradicts/
    supersedes edge that E relied on for abstention safety.

    When NEURON-4 exports a replay hook, swap this function without changing QUBO.
    """
    n = len(mask)
    kept_types = Counter(candidates[i]["type"] for i in range(n) if mask[i] == 1)
    cut_types = Counter(candidates[i]["type"] for i in range(n) if mask[i] == 0)
    # Safety delta vs E-default (gold mask)
    gold = [c["gold_keep"] for c in candidates]
    # Proxy: start from E reference rates on the mini-eval slice
    if not questions:
        return {"coverage": None, "confident_wrong_rate": None, "n_eval": 0,
                "note": "no mini-eval questions"}
    n_ans = 0; n_wrong = 0; n_abs = 0
    for q in questions:
        ref = q.get("E_boundary_ref") or {}
        outcome = ref.get("outcome")
        # Adjust: if we KEEP unrelated_similar, inflate wrong risk on distractor kinds
        if q.get("kind") == "distractor" and kept_types.get("unrelated_similar", 0) > 0:
            # may flip abstain/correct -> wrong
            if outcome in ("correct", "abstain", None):
                n_ans += 1; n_wrong += 1
                continue
        # If we CUT all contradicts/supersedes, conflict/latest may become wrong instead of abstain
        if q.get("kind") in ("conflict", "latest"):
            if cut_types.get("contradicts", 0) == sum(1 for c in candidates if c["type"] == "contradicts") \
               and cut_types.get("supersedes", 0) == sum(1 for c in candidates if c["type"] == "supersedes"):
                if outcome == "abstain":
                    n_ans += 1; n_wrong += 1
                    continue
        if outcome == "abstain" or ref.get("abstain") == 1 or ref.get("answer") in (None, "ABSTAIN"):
            n_abs += 1
        elif outcome == "wrong" or ref.get("wrong") == 1:
            n_ans += 1; n_wrong += 1
        else:
            n_ans += 1
    total = len(questions)
    coverage = n_ans / total if total else 0.0
    cwr = n_wrong / n_ans if n_ans else 0.0
    return {
        "coverage": coverage,
        "confident_wrong_rate": cwr,
        "n_eval": total,
        "n_answered": n_ans,
        "n_wrong": n_wrong,
        "n_abstain": n_abs,
        "kept_types": dict(kept_types),
        "note": "pilot proxy using E_boundary reference outcomes + mask safety adjustments",
    }


def metrics_for_mask(mask, candidates, a, b, questions, byid, structural_edges, edges_E_all):
    mask = [int(x) for x in mask]
    Q = qubo_value(mask, a, b)
    gold = [c["gold_keep"] for c in candidates]
    bal = sum(1 for i in range(len(mask)) if mask[i] == gold[i]) / len(mask)
    ev = lightweight_eval(candidates, mask, questions, byid, edges_E_all)
    stor = storage_bytes(candidates, mask, structural_edges)
    return {
        "objective_score": -Q,
        "qubo_Q": Q,
        "boundary_accuracy": bal,
        "confident_wrong_rate": ev.get("confident_wrong_rate"),
        "coverage": ev.get("coverage"),
        "storage_cost_bytes": stor,
        "eval_detail": {k: v for k, v in ev.items() if k != "kept_types"},
        "bitstring": "".join(str(x) for x in mask),
        "n_kept": sum(mask),
    }


def load_neuron4_export(path: Path):
    data = json.loads(path.read_text())
    edges = data["edges"]
    facts = data["facts"]
    questions = data.get("questions", [])
    return edges, facts, questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["neuron3_e", "neuron4"], default="neuron3_e")
    ap.add_argument("--edges", type=Path, default=None, help="NEURON-4 export JSON")
    ap.add_argument("--n", type=int, default=N_VARS)
    args = ap.parse_args()
    assert 10 <= args.n <= 20

    if args.source == "neuron3_e":
        mod, memories, facts, edges_E = load_neuron3_pilot()
        byid = fact_meta(facts)
        questions = pick_mini_eval(mod, memories, facts)
        pilot = "NEURON-3-E"
        structural = [(a, b, t) for a, b, t in edges_E if t in STRUCTURAL]
    else:
        if not args.edges:
            sys.exit("--edges required for neuron4 source")
        edges_E, facts, questions = load_neuron4_export(args.edges)
        # normalize edges to tuples
        edges_E = [(e[0], e[1], e[2]) for e in edges_E]
        byid = fact_meta(facts)
        structural = [(a, b, t) for a, b, t in edges_E if t in STRUCTURAL]
        pilot = "NEURON-4"
        mod = None

    candidates = select_candidates(edges_E, byid, n=args.n, seed=INSTANCE_SEED)
    if len(candidates) < 10:
        sys.exit(f"Not enough candidate edges: {len(candidates)}")
    a, b = build_qubo(candidates)
    h, J, const = to_ising(a, b)

    # Baselines for reference
    n = len(candidates)
    keep_all = [1] * n
    cut_all = [0] * n
    gold_mask = [c["gold_keep"] for c in candidates]
    baselines = {
        "keep_all": metrics_for_mask(keep_all, candidates, a, b, questions, byid, structural, edges_E),
        "cut_all": metrics_for_mask(cut_all, candidates, a, b, questions, byid, structural, edges_E),
        "gold_mask": metrics_for_mask(gold_mask, candidates, a, b, questions, byid, structural, edges_E),
    }

    type_counts = Counter(c["type"] for c in candidates)
    instance = {
        "pilot": pilot,
        "prereg": str(ROOT / "PREREG.md"),
        "instance_seed": INSTANCE_SEED,
        "n": n,
        "lambda_S": LAMBDA_S,
        "A_TYPE": A_TYPE,
        "candidates": candidates,
        "a": a.tolist(),
        "b": b.tolist(),
        "ising_h": h.tolist(),
        "ising_J": J.tolist(),
        "ising_const": const,
        "gold_mask": gold_mask,
        "structural_n": len(structural),
        "type_counts": dict(type_counts),
        "mini_eval_n": len(questions),
        "questions": questions,
        "baselines": baselines,
        "source_edge_n": len(edges_E),
        "note": "QUBO coefficients frozen per PREREG; solvers must not use gold_mask.",
    }
    tag = f"{pilot.replace('-', '_').lower()}_n{n}_s{INSTANCE_SEED}"
    out_json = PROB / f"instance_{tag}.json"
    out_npz = PROB / f"qubo_{tag}.npz"
    # Drop bulky questions from npz companion; keep in json
    np.savez(out_npz, a=a, b=b, h=h, J=J, gold=np.array(gold_mask))
    out_json.write_text(json.dumps(instance, indent=2, default=str))
    meta = {
        "instance_json": str(out_json),
        "qubo_npz": str(out_npz),
        "sha256_json": sha_bytes(out_json.read_bytes()),
        "n": n,
        "pilot": pilot,
        "type_counts": dict(type_counts),
        "baselines_objective": {k: v["objective_score"] for k, v in baselines.items()},
    }
    (PROB / f"meta_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return out_json


if __name__ == "__main__":
    main()
