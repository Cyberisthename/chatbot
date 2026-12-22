"""Frozen analysis for tutor pilot. No peeking / no re-tuning."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARMS = ["tutor", "no_expl", "shuffled", "star"]
PRIMARY_CONTRASTS = [("tutor", "no_expl"), ("tutor", "shuffled")]  # H1, Holm
EXPLORATORY = [("star", "shuffled"), ("tutor", "star")]  # H2, H3


def paired_bootstrap(diff: np.ndarray, n_boot: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return {"mean": float("nan"), "p": float("nan"), "ci": [float("nan"), float("nan")]}
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        means.append(diff[idx].mean())
    means = np.asarray(means)
    # two-sided p vs 0
    p = 2 * min((means >= 0).mean(), (means <= 0).mean())
    p = float(min(1.0, max(p, 1.0 / (n_boot + 1))))
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(diff.mean()), "p": p, "ci": [float(lo), float(hi)]}


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        adjusted = (m - rank) * pvals[i]
        running = max(running, adjusted)
        adj[i] = min(1.0, running)
    return adj


def main():
    runs = json.loads((RESULTS / "all_runs.json").read_text())
    by_arm: Dict[str, List[dict]] = defaultdict(list)
    for r in runs:
        by_arm[r["arm"]].append(r)
    for a in ARMS:
        by_arm[a] = sorted(by_arm[a], key=lambda r: r["seed"])

    summary = {"arms": {}, "contrasts": {}, "decision": {}}

    def metric_vec(arm: str, key: str):
        rows = by_arm[arm]
        if key == "primary":
            return np.array([r["primary_held_out_tasks_macro"] for r in rows], dtype=float)
        if key == "held_len":
            return np.array([r["held_out_lengths"]["acc"] for r in rows], dtype=float)
        if key == "id":
            return np.array([r["id_probe"]["acc"] for r in rows], dtype=float)
        raise KeyError(key)

    for arm in ARMS:
        rows = by_arm[arm]
        summary["arms"][arm] = {
            "n_seeds": len(rows),
            "primary_mean": float(np.mean([r["primary_held_out_tasks_macro"] for r in rows])),
            "primary_std": float(np.std([r["primary_held_out_tasks_macro"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
            "held_len_mean": float(np.mean([r["held_out_lengths"]["acc"] for r in rows])),
            "id_mean": float(np.mean([r["id_probe"]["acc"] for r in rows])),
            "final_slice_mean": float(np.mean([r["final_slice"] for r in rows if r["final_slice"] is not None])) if any(r["final_slice"] is not None for r in rows) else None,
            "star_keep_rate_mean": float(np.mean([r["star_stats"]["keep_rate"] for r in rows if r.get("star_stats")])) if arm == "star" else None,
        }

    # H1 contrasts on primary
    h1_ps = []
    h1_details = []
    for a, b in PRIMARY_CONTRASTS:
        diff = metric_vec(a, "primary") - metric_vec(b, "primary")
        boot = paired_bootstrap(diff, seed=11)
        h1_ps.append(boot["p"])
        h1_details.append({"contrast": f"{a}-{b}", **boot, "raw_diff_per_seed": diff.tolist()})
    adj = holm(h1_ps)
    for d, p_adj in zip(h1_details, adj):
        d["p_holm"] = p_adj
        summary["contrasts"][d["contrast"]] = d

    tutor_beats_both = all(
        summary["contrasts"][f"tutor-{c}"]["mean"] > 0 and summary["contrasts"][f"tutor-{c}"]["p_holm"] < 0.05
        for c in ("no_expl", "shuffled")
    )
    tutor_beats_one = sum(
        1 for c in ("no_expl", "shuffled")
        if summary["contrasts"][f"tutor-{c}"]["mean"] > 0 and summary["contrasts"][f"tutor-{c}"]["p_holm"] < 0.05
    )

    if tutor_beats_both:
        decision = "SUPPORT H1"
    elif tutor_beats_one == 1:
        decision = "PARTIAL H1"
    else:
        decision = "NOT SUPPORTED H1"

    summary["decision"]["H1"] = decision

    # Exploratory H2/H3
    for a, b in EXPLORATORY:
        diff = metric_vec(a, "primary") - metric_vec(b, "primary")
        boot = paired_bootstrap(diff, seed=22)
        key = f"{a}-{b}"
        summary["contrasts"][key] = {**boot, "p_holm": None, "exploratory": True, "raw_diff_per_seed": diff.tolist()}

    h2 = summary["contrasts"]["star-shuffled"]
    h3 = summary["contrasts"]["tutor-star"]
    summary["decision"]["H2_exploratory"] = "star>shuffled" if h2["mean"] > 0 and h2["p"] < 0.05 else "not supported"
    summary["decision"]["H3_exploratory"] = "tutor>star" if h3["mean"] > 0 and h3["p"] < 0.05 else "not supported"

    # secondary metrics briefly
    for key in ("held_len", "id"):
        for a, b in PRIMARY_CONTRASTS:
            diff = metric_vec(a, key) - metric_vec(b, key)
            boot = paired_bootstrap(diff, seed=33)
            summary["contrasts"][f"{a}-{b}_{key}"] = {**boot, "exploratory_secondary": True}

    # student teacher if present
    st_path = RESULTS / "student_teacher.json"
    if st_path.exists():
        st = json.loads(st_path.read_text())
        summary["student_teacher"] = st
        filt = next((x for x in st if x["filter_on"]), None)
        unf = next((x for x in st if not x["filter_on"]), None)
        if filt and unf:
            summary["decision"]["student_teacher"] = {
                "filtered_primary": filt["primary"],
                "unfiltered_primary": unf["primary"],
                "filtered_beats_unfiltered": filt["primary"] > unf["primary"],
            }

    # scaling recommendation heuristic (predeclared soft rule in RESULTS prose)
    primary_tutor = summary["arms"]["tutor"]["primary_mean"]
    primary_shuf = summary["arms"]["shuffled"]["primary_mean"]
    gap = primary_tutor - primary_shuf
    worth = decision.startswith("SUPPORT") and gap >= 0.05 and primary_tutor >= 0.25
    summary["decision"]["worth_scaling_319M"] = bool(worth)
    summary["decision"]["scaling_note"] = (
        "Pilot supports H1 with meaningful gap and non-trivial absolute accuracy → consider a Kaggle tutor run on a small/base checkpoint first, not jumping straight to 319M."
        if worth else
        "Do not scale to 319M yet; fix curriculum/capacity on the pilot first or accept null."
    )

    (RESULTS / "analysis_summary.json").write_text(json.dumps(summary, indent=2))

    # Write RESULTS.md
    lines = []
    lines.append("# JARVIS Tutor Pilot — RESULTS")
    lines.append("")
    lines.append(f"**Decision (H1):** {decision}")
    lines.append(f"**H2 (star>shuffled, exploratory):** {summary['decision']['H2_exploratory']}")
    lines.append(f"**H3 (tutor>star, exploratory):** {summary['decision']['H3_exploratory']}")
    lines.append(f"**Worth scaling to 319M now?** {summary['decision']['worth_scaling_319M']} — {summary['decision']['scaling_note']}")
    lines.append("")
    lines.append("## Arm means (primary = held-out tasks COUNT/ADD macro exact-match)")
    lines.append("")
    lines.append("| Arm | primary mean±std | held-out lengths | in-dist probe | final slice |")
    lines.append("|-----|------------------|------------------|---------------|-------------|")
    for arm in ARMS:
        a = summary["arms"][arm]
        fs = f"{a['final_slice_mean']:.1f}" if a["final_slice_mean"] is not None else "—"
        lines.append(
            f"| {arm} | {a['primary_mean']:.3f}±{a['primary_std']:.3f} | {a['held_len_mean']:.3f} | {a['id_mean']:.3f} | {fs} |"
        )
    lines.append("")
    lines.append("## Contrasts")
    lines.append("")
    for a, b in PRIMARY_CONTRASTS:
        d = summary["contrasts"][f"{a}-{b}"]
        lines.append(f"- **{a}−{b}** (H1): Δ={d['mean']:.3f}, p={d['p']:.4f}, p_Holm={d['p_holm']:.4f}, 95% CI [{d['ci'][0]:.3f},{d['ci'][1]:.3f}]")
    for a, b in EXPLORATORY:
        d = summary["contrasts"][f"{a}-{b}"]
        lines.append(f"- **{a}−{b}** (exploratory): Δ={d['mean']:.3f}, p={d['p']:.4f}, 95% CI [{d['ci'][0]:.3f},{d['ci'][1]:.3f}]")
    if "student_teacher" in summary["decision"]:
        st = summary["decision"]["student_teacher"]
        lines.append("")
        lines.append("## Student-as-teacher (optional)")
        lines.append(f"- Filtered primary={st['filtered_primary']:.3f}, unfiltered={st['unfiltered_primary']:.3f}, filtered_wins={st['filtered_beats_unfiltered']}")
    lines.append("")
    lines.append("## Plain-words verdict")
    lines.append("")
    lines.append(_plain(summary, decision))
    lines.append("")
    lines.append("See PREREG.md for frozen design. All quantum/LLM-teacher claims: none — programmatic teacher only.")
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("Wrote", RESULTS / "analysis_summary.json")
    print("Wrote", ROOT / "RESULTS.md")
    print("H1:", decision)


def _plain(summary, decision) -> str:
    a = summary["arms"]
    return (
        f"We trained a tiny ~1M JARVIS from scratch with a rule-based teacher. "
        f"Tutor primary={a['tutor']['primary_mean']:.2f}, no_expl={a['no_expl']['primary_mean']:.2f}, "
        f"shuffled={a['shuffled']['primary_mean']:.2f}, star={a['star']['primary_mean']:.2f}. "
        f"H1 decision: {decision}. "
        f"Scaling call: {summary['decision']['scaling_note']}"
    )


if __name__ == "__main__":
    main()
