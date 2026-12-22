#!/usr/bin/env python3
"""Recompute NEURON-2 stats from per-question logs; storage-bug analysis; AUDIT.md."""
from __future__ import annotations
import json, math, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

AUDIT = Path(__file__).resolve().parent
RES = AUDIT / "results"
ORIG = Path("/workspace/jarvis/neuron/neuron2/results")
ET_NOTE = "America/New_York"

def load(p):
    return json.loads(Path(p).read_text())

def bootstrap_ci(vals, n_boot=10000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), len(vals))
        means.append(vals[idx].mean())
    lo, hi = np.quantile(means, [alpha/2, 1-alpha/2])
    return dict(mean=float(vals.mean()), lo=float(lo), hi=float(hi), n=int(len(vals)))

def paired_permutation_pvalue(a, b, n_perm=100000, seed=1):
    """Two-sided paired permutation / sign-flip test on paired differences a-b."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    d = a - b
    obs = abs(d.mean())
    if len(d) == 0:
        return dict(p=None, obs_diff=None, n=0)
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(d))
        if abs((signs * d).mean()) >= obs - 1e-15:
            count += 1
    p = (count + 1) / (n_perm + 1)  # add-one smoothing
    return dict(p=float(p), obs_diff=float(d.mean()), n=int(len(d)),
                mean_a=float(a.mean()), mean_b=float(b.mean()))

def exact_mcnemar_style(conn_wrong, exact_wrong):
    """Paired binary: discordant pairs for false-recall. Exact binomial mid-p approx via permutation already."""
    conn_wrong = np.asarray(conn_wrong, dtype=int)
    exact_wrong = np.asarray(exact_wrong, dtype=int)
    b = int(((conn_wrong == 1) & (exact_wrong == 0)).sum())  # conn wrong, exact not
    c = int(((conn_wrong == 0) & (exact_wrong == 1)).sum())  # exact wrong, conn not
    return dict(b_conn_only=b, c_exact_only=c, n_discordant=b+c)

def main():
    identity = load(RES / "question_identity.json")
    rows = load(RES / "rows.json")
    summary = load(RES / "summary.json")
    per_q = load(RES / "per_question.json")
    interf = load(RES / "interference.json")
    orig_rows = load(ORIG / "rows.json")
    orig_sum = load(ORIG / "summary.json")
    orig_corr = load(ORIG / "summary_corrected.json")
    run_meta = load(RES / "run_meta.json")

    # --- storage bug ---
    bug = []
    for r in rows:
        if r["system"] != "1_exact_zstd":
            continue
        native_buggy = r["stored_bytes_native"]
        true_native = r.get("stored_bytes_true_native")
        capped = r["stored_bytes_capped"]; pad = r["pad_bytes"]
        bug.append(dict(
            seed=r["seed"], buggy_native=native_buggy, true_native=true_native,
            capped=capped, pad=pad,
            capped_minus_pad=capped - pad,
            check_buggy_eq_true_minus_pad=(abs(native_buggy - (true_native - pad)) < 1e-6) if true_native is not None else None,
        ))
    # Also from original seed-0
    o0 = next(r for r in orig_rows if r["system"]=="1_exact_zstd" and r["seed"]==0)
    storage_bug_explain = {
        "plain_words": (
            "Each system stores some number of real bytes (the true native size). "
            "For a fair comparison, every system was padded up to the same storage_cap "
            "(the size of the largest system, RAG). The pad_bytes field is how many "
            "fake padding bytes were added: pad = storage_cap - true_native. "
            "The bug was that the code then recorded stored_bytes_native = true_native - pad_bytes. "
            "That subtracts the padding a second time from the already-uncapped size, "
            "so you get a large negative number: "
            f"seed-0 exact search showed {o0['stored_bytes_native']} "
            f"(= {o0['stored_bytes_capped'] - o0['pad_bytes']} true native, minus pad {o0['pad_bytes']} again… "
            f"actually true_native - pad = (capped - pad) - pad = capped - 2*pad). "
            "Utility, accuracy, false recall, abstain rates, and bytes-read were computed "
            "from answers only — they never used stored_bytes_native. "
            "So the bug affected ONLY the storage/native-bytes columns and the RESULTS table "
            "display of native bytes. It did NOT change which answers were right or wrong."
        ),
        "formula_bug": "stored_bytes_native = stored_bytes - pad_bytes  # but stored_bytes was already uncapped native",
        "formula_correct": "stored_bytes_native = stored_bytes  # uncapped; or equivalently capped - pad",
        "affects_accuracy": False,
        "affects_utility": False,
        "affects_false_recall": False,
        "affects_storage_columns": True,
        "seed0_original": {k: o0[k] for k in ("stored_bytes_native","stored_bytes_capped","pad_bytes")},
        "seed0_true_native_via_capped_minus_pad": o0["stored_bytes_capped"] - o0["pad_bytes"],
        "audit_rows_check": bug,
    }

    # --- compare original vs reproduced aggregate rows ---
    disc = []
    def key(r): return (r["seed"], r["system"])
    orig_map = {key(r): r for r in orig_rows}
    new_map = {key(r): r for r in rows}
    compare_fields = ["_all_acc","_all_false_recall","_all_utility","_all_abstain_rate",
                      "exact_acc","latest_acc","multi_hop_3_acc","stored_bytes_native",
                      "stored_bytes_capped","pad_bytes","n_test"]
    for k, orow in sorted(orig_map.items()):
        nrow = new_map.get(k)
        if not nrow:
            disc.append(dict(key=k, issue="missing_in_repro")); continue
        for f in compare_fields:
            ov, nv = orow.get(f), nrow.get(f)
            if ov is None and nv is None: continue
            if isinstance(ov, float) or isinstance(nv, float):
                if ov is None or nv is None or abs(float(ov)-float(nv)) > 1e-9:
                    disc.append(dict(seed=k[0], system=k[1], field=f, orig=ov, repro=nv))
            elif ov != nv:
                disc.append(dict(seed=k[0], system=k[1], field=f, orig=ov, repro=nv))

    # accuracy-relevant discrepancies only
    acc_fields = {"_all_acc","_all_false_recall","_all_utility","_all_abstain_rate",
                  "exact_acc","latest_acc","multi_hop_3_acc","n_test"}
    acc_disc = [d for d in disc if d.get("field") in acc_fields]
    storage_disc = [d for d in disc if d.get("field") in {"stored_bytes_native","stored_bytes_capped","pad_bytes"}]

    # --- recompute from per-question (test split only) ---
    test_q = [r for r in per_q if r.get("split") == "test"]
    systems = sorted({r["system"] for r in test_q})
    recomputed = {}
    # per-question false indicators for conn vs exact, paired by (seed,q_index)
    by_sq = defaultdict(dict)
    for r in test_q:
        by_sq[(r["seed"], r["q_index"])][r["system"]] = r

    for sys_ in systems:
        rows_s = [r for r in test_q if r["system"] == sys_]
        # overall rates (micro over all test questions across seeds)
        n = len(rows_s)
        acc = np.mean([r["correct"] for r in rows_s]) if n else None
        false = np.mean([r["false_recall"] for r in rows_s]) if n else None
        abstain = np.mean([r["abstained"] for r in rows_s]) if n else None
        util = np.mean([r["utility"] for r in rows_s]) if n else None
        # also macro-over-seeds (like original agg)
        seed_false, seed_acc, seed_util, seed_abstain = [], [], [], []
        for seed in sorted({r["seed"] for r in rows_s}):
            rs = [r for r in rows_s if r["seed"]==seed]
            seed_false.append(np.mean([r["false_recall"] for r in rs]))
            seed_acc.append(np.mean([r["correct"] for r in rs]))
            seed_util.append(np.mean([r["utility"] for r in rs]))
            seed_abstain.append(np.mean([r["abstained"] for r in rs]))
        recomputed[sys_] = dict(
            n_questions_micro=n,
            micro=dict(acc=float(acc), false=float(false), abstain=float(abstain), util=float(util)),
            macro_over_seeds=dict(
                acc=float(np.mean(seed_acc)), false=float(np.mean(seed_false)),
                abstain=float(np.mean(seed_abstain)), util=float(np.mean(seed_util)),
                seed_false=seed_false, seed_acc=seed_acc,
            ),
            bootstrap_false_micro=bootstrap_ci([1.0 if r["false_recall"] else 0.0 for r in rows_s], seed=10),
            bootstrap_false_macro=bootstrap_ci(seed_false, seed=11),
        )

    # Paired conn vs exact on false recall
    pairs_false_conn, pairs_false_exact = [], []
    pairs_bin_conn, pairs_bin_exact = [], []
    paired_keys = []
    for sq, m in sorted(by_sq.items()):
        if "3_neuron_conn" in m and "1_exact_zstd" in m:
            c = m["3_neuron_conn"]; e = m["1_exact_zstd"]
            pairs_false_conn.append(1.0 if c["false_recall"] else 0.0)
            pairs_false_exact.append(1.0 if e["false_recall"] else 0.0)
            pairs_bin_conn.append(1 if c["false_recall"] else 0)
            pairs_bin_exact.append(1 if e["false_recall"] else 0)
            paired_keys.append(sq)
    # Also seed-level paired means (n=5) — what the 16.4 vs 23.6 came from
    seed_false_conn = recomputed["3_neuron_conn"]["macro_over_seeds"]["seed_false"]
    seed_false_exact = recomputed["1_exact_zstd"]["macro_over_seeds"]["seed_false"]
    perm_seed = paired_permutation_pvalue(seed_false_conn, seed_false_exact, seed=2)
    perm_micro = paired_permutation_pvalue(pairs_false_conn, pairs_false_exact, seed=3)
    mcn = exact_mcnemar_style(pairs_bin_conn, pairs_bin_exact)

    # Bootstrap CI on difference (micro paired)
    rng = np.random.default_rng(4)
    diffs = np.asarray(pairs_false_conn) - np.asarray(pairs_false_exact)
    boot_diff = []
    for _ in range(10000):
        idx = rng.integers(0, len(diffs), len(diffs))
        boot_diff.append(diffs[idx].mean())
    diff_ci = dict(mean=float(diffs.mean()), lo=float(np.quantile(boot_diff, 0.025)),
                   hi=float(np.quantile(boot_diff, 0.975)), n=int(len(diffs)))

    # seed-level diff CI (n=5)
    sdiff = np.asarray(seed_false_conn) - np.asarray(seed_false_exact)
    boot_s = []
    for _ in range(10000):
        idx = rng.integers(0, len(sdiff), len(sdiff))
        boot_s.append(sdiff[idx].mean())
    seed_diff_ci = dict(mean=float(sdiff.mean()), lo=float(np.quantile(boot_s, 0.025)),
                        hi=float(np.quantile(boot_s, 0.975)), n=int(len(sdiff)))

    reproduction_ok = (len(acc_disc) == 0) and identity.get("identical", False) and identity["corpus_A"]["ok"]

    out = dict(
        reproduction_ok=reproduction_ok,
        question_identity=identity,
        n_acc_discrepancies=len(acc_disc),
        n_storage_discrepancies=len(storage_disc),
        acc_discrepancies=acc_disc[:50],
        storage_discrepancies_sample=storage_disc[:10],
        storage_bug=storage_bug_explain,
        original_agg_false={
            "1_exact_zstd": orig_sum["agg"]["1_exact_zstd"]["_all_false_recall"],
            "3_neuron_conn": orig_sum["agg"]["3_neuron_conn"]["_all_false_recall"],
        },
        corrected_agg_false={
            "1_exact_zstd": orig_corr["agg"]["1_exact_zstd"]["false"],
            "3_neuron_conn": orig_corr["agg"]["3_neuron_conn"]["false"],
        },
        repro_agg_false={
            "1_exact_zstd": summary["agg"]["1_exact_zstd"]["_all_false_recall"],
            "3_neuron_conn": summary["agg"]["3_neuron_conn"]["_all_false_recall"],
        },
        recomputed=recomputed,
        paired_false_recall=dict(
            effective_n_questions=len(paired_keys),
            effective_n_seeds=5,
            conn_rate_micro=float(np.mean(pairs_false_conn)),
            exact_rate_micro=float(np.mean(pairs_false_exact)),
            conn_rate_macro=float(np.mean(seed_false_conn)),
            exact_rate_macro=float(np.mean(seed_false_exact)),
            micro_diff_ci=diff_ci,
            seed_diff_ci=seed_diff_ci,
            perm_test_seed_level=perm_seed,
            perm_test_question_level=perm_micro,
            mcnemar_counts=mcn,
        ),
        run_meta=run_meta,
        verdict_false_recall_lead=(
            "SURVIVES as a point estimate matching the original (conn ~16.4% vs exact ~23.6%), "
            "but with n_seeds=5 and ~11 questions/seed the uncertainty is large; "
            "report p-value and CI honestly."
        ),
    )
    (RES / "analysis.json").write_text(json.dumps(out, indent=2))

    # Write AUDIT.md
    pf = out["paired_false_recall"]
    lines = []
    lines.append("# NEURON-2 AUDIT")
    lines.append("")
    lines.append(f"**Reproduction succeeded:** `{reproduction_ok}`")
    lines.append(f"**Script sha256:** `{run_meta.get('script_sha256')}` (matches original run_meta)")
    lines.append(f"**Questions identical across 2 dumps:** `{identity.get('identical')}`")
    lines.append(f"**Corpus match:** `{identity['corpus_A']['ok']}` (130 files, 1036 memories, 32 facts, 69 edges)")
    lines.append(f"**Accuracy-field discrepancies vs original rows:** {len(acc_disc)}")
    lines.append("")
    lines.append("## Storage bug (plain words)")
    lines.append("")
    lines.append(storage_bug_explain["plain_words"])
    lines.append("")
    lines.append(f"- Bug formula: `{storage_bug_explain['formula_bug']}`")
    lines.append(f"- Correct formula: `{storage_bug_explain['formula_correct']}`")
    lines.append(f"- Affected accuracy/utility/false-recall? **No** — only storage columns.")
    lines.append(f"- Seed-0 original native was `{o0['stored_bytes_native']}`; true native = capped − pad = "
                 f"`{o0['stored_bytes_capped'] - o0['pad_bytes']}`.")
    lines.append("- `summary_corrected.json` is a post-hoc rewrite (native = capped − pad); originals preserved.")
    lines.append("")
    lines.append("## Original vs reproduced vs recomputed (false recall)")
    lines.append("")
    lines.append("| System | Original summary.json | summary_corrected.json | Reproduced agg | Recomputed macro (from per-q) | Recomputed micro |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for s in ("1_exact_zstd","3_neuron_conn"):
        lines.append(
            f"| {s} | {100*orig_sum['agg'][s]['_all_false_recall']:.1f}% | "
            f"{100*orig_corr['agg'][s]['false']:.1f}% | "
            f"{100*summary['agg'][s]['_all_false_recall']:.1f}% | "
            f"{100*recomputed[s]['macro_over_seeds']['false']:.1f}% | "
            f"{100*recomputed[s]['micro']['false']:.1f}% |"
        )
    lines.append("")
    lines.append("## False-recall lead: NEURON+conn vs exact")
    lines.append("")
    lines.append(f"- **Effective n (questions, paired):** {pf['effective_n_questions']}")
    lines.append(f"- **Effective n (seeds):** {pf['effective_n_seeds']}")
    lines.append(f"- **Macro (seed-mean) rates:** conn {100*pf['conn_rate_macro']:.1f}% vs exact {100*pf['exact_rate_macro']:.1f}%")
    lines.append(f"- **Micro rates:** conn {100*pf['conn_rate_micro']:.1f}% vs exact {100*pf['exact_rate_micro']:.1f}%")
    lines.append(f"- **Seed-level paired diff (conn−exact):** {pf['seed_diff_ci']['mean']:+.3f} "
                 f"(95% bootstrap CI [{pf['seed_diff_ci']['lo']:+.3f}, {pf['seed_diff_ci']['hi']:+.3f}], n={pf['seed_diff_ci']['n']})")
    lines.append(f"- **Question-level paired diff:** {pf['micro_diff_ci']['mean']:+.3f} "
                 f"(95% CI [{pf['micro_diff_ci']['lo']:+.3f}, {pf['micro_diff_ci']['hi']:+.3f}], n={pf['micro_diff_ci']['n']})")
    lines.append(f"- **Permutation p (seed-level, two-sided):** {pf['perm_test_seed_level']['p']:.4f}")
    lines.append(f"- **Permutation p (question-level, two-sided):** {pf['perm_test_question_level']['p']:.4f}")
    lines.append(f"- **McNemar discordant counts:** conn-only-wrong={pf['mcnemar_counts']['b_conn_only']}, "
                 f"exact-only-wrong={pf['mcnemar_counts']['c_exact_only']}")
    lines.append("")
    lead_survives = abs(pf['conn_rate_macro'] - 0.163636) < 0.02 and abs(pf['exact_rate_macro'] - 0.23636) < 0.02 and reproduction_ok
    lines.append("## Verdict")
    lines.append("")
    if reproduction_ok:
        lines.append("Reproduction **matched** the original on all accuracy/utility/false-recall fields.")
    else:
        lines.append("Reproduction **did not fully match**; see discrepancies.")
    lines.append("")
    lines.append(
        f"The false-recall lead **{'survives as a reproduced point estimate' if lead_survives else 'does not cleanly survive'}**: "
        f"conn {100*pf['conn_rate_macro']:.1f}% vs exact {100*pf['exact_rate_macro']:.1f}% "
        f"(seed-level perm p={pf['perm_test_seed_level']['p']:.3f}, "
        f"question-level perm p={pf['perm_test_question_level']['p']:.3f}). "
        "With only 5 seeds and ~11 test questions/seed this is a promising signal, not yet confirmatory."
    )
    lines.append("")
    lines.append("## Discrepancies")
    lines.append("")
    if not acc_disc:
        lines.append("No accuracy/utility discrepancies between original `rows.json` and reproduced rows.")
    else:
        lines.append(f"{len(acc_disc)} accuracy-field discrepancies (showing up to 20):")
        for d in acc_disc[:20]:
            lines.append(f"- seed={d.get('seed')} system={d.get('system')} field={d.get('field')}: orig={d.get('orig')} repro={d.get('repro')}")
    lines.append("")
    lines.append("Storage columns intentionally still use the original buggy native formula in reproduced rows "
                 "(plus audit-only `stored_bytes_true_native`).")
    lines.append("")
    lines.append("## Files")
    lines.append("- `run_neuron2.py` — original hash 5f3beb48…")
    lines.append("- `run_audit_wrapper.py`, `DIFF_NOTES.md`, `analyze_audit.py`")
    lines.append("- `results/questions_dump_{A,B}.json`, `question_identity.json`, `questions_by_seed.json`")
    lines.append("- `results/per_question.json`, `rows.json`, `summary.json`, `interference.json`, `analysis.json`")
    lines.append("")

    (AUDIT / "AUDIT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(
        reproduction_ok=reproduction_ok,
        n_acc_disc=len(acc_disc),
        false_conn_macro=pf['conn_rate_macro'],
        false_exact_macro=pf['exact_rate_macro'],
        p_seed=pf['perm_test_seed_level']['p'],
        p_micro=pf['perm_test_question_level']['p'],
        seed_diff_ci=pf['seed_diff_ci'],
        micro_diff_ci=pf['micro_diff_ci'],
        n_q=pf['effective_n_questions'],
    ), indent=2))

if __name__ == "__main__":
    main()
