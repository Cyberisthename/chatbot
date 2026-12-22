#!/usr/bin/env python3
"""NEURON-3 analysis: everything recomputed from results/per_question.jsonl, storage.json, probe_pairs.jsonl."""
import json, numpy as np
from collections import defaultdict, Counter
from pathlib import Path
import run_neuron3 as R
OUT = Path(__file__).resolve().parent / "results"
rng = np.random.default_rng(20261105)
P = [json.loads(l) for l in open(OUT / "per_question.jsonl")]
ST = json.load(open(OUT / "storage.json")); PR = [json.loads(l) for l in open(OUT / "probe_pairs.jsonl")]
IN = json.load(open(OUT / "interference.json"))
S = R.SYSTEMS; seeds = sorted({r["seed"] for r in P})
def clus(metric, s, filt=lambda r: True):
    d = defaultdict(list)
    for r in P:
        if filt(r): d[r["cluster"]].append(r[s][metric])
    return d
summ = {}
for s in S:
    x = {}
    n = len(P)
    for m in ("correct", "wrong", "abstain", "util"):
        v = [r[s][m] for r in P]; x[m] = float(np.mean(v)); x[m + "_ci"] = R.cluster_boot(clus(m, s), R.N_BOOT, rng)
    ab = [r for r in P if r["gold"] == "ABSTAIN"]
    x["appropriate_abstention"] = float(np.mean([r[s]["abstain"] for r in ab]))
    x["appropriate_abstention_ci"] = R.cluster_boot(clus("abstain", s, lambda r: r["gold"] == "ABSTAIN"), R.N_BOOT, rng)
    ans = [r for r in P if r["gold"] != "ABSTAIN"]
    x["over_abstention"] = float(np.mean([r[s]["abstain"] for r in ans]))
    for k in R.KINDS:
        kk = [r for r in P if r["kind"] == k]
        x[f"{k}_acc"] = float(np.mean([r[s]["correct"] for r in kk])) if kk else None
        x[f"{k}_false"] = float(np.mean([r[s]["wrong"] for r in kk])) if kk else None
    x["multi_hop_ci"] = R.cluster_boot(clus("correct", s, lambda r: r["kind"] == "multi_hop_3"), R.N_BOOT, rng)
    x["per_seed_false"] = [float(np.mean([r[s]["wrong"] for r in P if r["seed"] == sd])) for sd in seeds]
    x["per_seed_correct"] = [float(np.mean([r[s]["correct"] for r in P if r["seed"] == sd])) for sd in seeds]
    x["per_seed_util"] = [float(np.mean([r[s]["util"] for r in P if r["seed"] == sd])) for sd in seeds]
    st = [z for z in ST if z["system"] == s]
    assert all(z["native_bytes"] > 0 and z["pad_bytes"] >= 0 and z["native_bytes"] + z["pad_bytes"] == z["capped_bytes"] for z in st)
    x["native_bytes"] = float(np.mean([z["native_bytes"] for z in st]))
    x["bytes_per_correct"] = x["native_bytes"] / max(1e-9, sum(r[s]["correct"] for r in ans) / len(seeds))
    ii = [z for z in IN if z["system"] == s]
    pre = {sd: float(np.mean([r[s]["correct"] for r in P if r["seed"] == sd])) for sd in seeds}
    x["interference_delta_acc"] = float(np.mean([z["post_acc"] - pre[z["seed"]] for z in ii]))
    summ[s] = x
x0 = summ["0_exact_zstd"]["native_bytes"]
for s in S: summ[s]["storage_overhead_vs_exact"] = summ[s]["native_bytes"] / x0 - 1
def test(a, b, metric="wrong"):
    d = defaultdict(list)
    for r in P: d[r["cluster"]].append(r[a][metric] - r[b][metric])
    obs, p = R.cluster_signflip(d, R.N_PERM, rng)
    lo, hi = R.cluster_boot(d, R.N_BOOT, rng)
    seed_d = [float(np.mean([r[a][metric] - r[b][metric] for r in P if r["seed"] == sd])) for sd in seeds]
    return dict(a=a, b=b, metric=metric, diff=obs, ci=(lo, hi), p=p, seeds_a_lower=sum(1 for v in seed_d if v < 0),
                n_q=sum(len(v) for v in d.values()), n_clusters=len(d))
primary = [test("A_normal", "0_exact_zstd"), test("A_normal", "B_random"), test("A_normal", "C_wronglabel")]
for t, pa in zip(primary, R.holm([t["p"] for t in primary])): t["p_holm"] = pa
secondary = [test("D_weighted", "A_normal"), test("E_boundary", "A_normal"), test("A_normal", "0_rag")]
for t, pa in zip(secondary, R.holm([t["p"] for t in secondary])): t["p_holm"] = pa
util_tests = [test("D_weighted", "A_normal", "util"), test("E_boundary", "A_normal", "util")]
labels = ["related", "contradictory", "similar_unrelated", "outdated", "uncertain"]
probe = {}
for s in S[2:]:
    rr = [r for r in PR if r["system"] == s]
    g = [r["gold"] for r in rr]; p_ = [r["pred"] for r in rr]
    f1 = R.macro_f1(g, p_, labels)
    bs = []
    idx = np.arange(len(rr))
    for _ in range(R.N_BOOT):
        k = rng.choice(idx, len(idx)); bs.append(R.macro_f1([g[i] for i in k], [p_[i] for i in k], labels))
    conf = {gl: dict(Counter(p_[i] for i in range(len(rr)) if g[i] == gl)) for gl in labels}
    brier = float(np.mean([(r["conf"] - (r["pred"] == r["gold"])) ** 2 for r in rr]))
    probe[s] = dict(macro_f1=f1, ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), confusion=conf,
                    brier=brier, n_pairs=len(rr), gold_counts=dict(Counter(g)))
# E vs A F1 paired bootstrap
ra = [r for r in PR if r["system"] == "A_normal"]; re_ = [r for r in PR if r["system"] == "E_boundary"]
idx = np.arange(len(ra)); dd = []
for _ in range(R.N_BOOT):
    k = rng.choice(idx, len(idx))
    dd.append(R.macro_f1([re_[i]["gold"] for i in k], [re_[i]["pred"] for i in k], labels) -
              R.macro_f1([ra[i]["gold"] for i in k], [ra[i]["pred"] for i in k], labels))
f1_diff = dict(diff=probe["E_boundary"]["macro_f1"] - probe["A_normal"]["macro_f1"],
               ci=(float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))))
A = primary
V = {}
V["H1_replication_A_lt_exact"] = "SUPPORTED" if A[0]["diff"] < 0 and A[0]["p_holm"] < 0.05 else "NOT SUPPORTED"
V["H2_structure_A_lt_B"] = "SUPPORTED" if A[1]["diff"] < 0 and A[1]["p_holm"] < 0.05 else "NOT SUPPORTED"
V["H3_labels_A_lt_C"] = "SUPPORTED" if A[2]["diff"] < 0 and A[2]["p_holm"] < 0.05 else "NOT SUPPORTED"
d = secondary[0]; ud = util_tests[0]
V["H4_weights_D_ge_A"] = ("D better" if d["diff"] < 0 and d["p_holm"] < 0.05 else "D≈A or worse") + f" (util diff {ud['diff']:+.3f}, CI {ud['ci'][0]:+.3f}..{ud['ci'][1]:+.3f})"
e = secondary[1]
V["H5_boundaries_E_gg_A"] = "SUPPORTED" if (e["diff"] < 0 and e["p_holm"] < 0.05 and f1_diff["diff"] >= 0.10 and f1_diff["ci"][0] > 0) else "NOT SUPPORTED"
lex = [r["lex_overlap"] for r in P]
res = dict(summary=summ, primary_tests=primary, secondary_tests=secondary, util_tests=util_tests, probe=probe,
           probe_f1_E_minus_A=f1_diff, verdicts=V, n_questions=len(P), n_seeds=len(seeds),
           n_unique_clusters=len({r["cluster"] for r in P}), kind_counts=dict(Counter(r["kind"] for r in P)),
           lex_overlap_mean=float(np.mean(lex)), lex_overlap_median=float(np.median(lex)))
(OUT / "analysis.json").write_text(json.dumps(res, indent=1))
print(json.dumps(V, indent=1))
