# RESULTS: Y/Z/G Cognitive Router (separate module)

**Finished:** 2026-11-03 14:26:29 ET (America/New_York)  
**Prereg:** `PREREG.md`  
**Code:** `/workspace/jarvis/yzg_router/` (does **not** modify `chat_rag/` or chatbot repos)  
**Primitives:** classical copies of PR #164 `YBit` / `ZBit` / `GGraph` under `lib/primitives/`. **Not qubits.** GGraph still compresses to **2 numbers** (even/odd mass).

## Data

| | |
|--|--|
| Labeled questions | **120** (`data/questions.jsonl`) |
| Packs | uploads 90 / dictionary 20 / books 10 |
| Intents labeled | 24 (debug/explain/rewrite × 8) |
| Split | stratified 70/30 → **train 84 / test 36** (`results/split.json`) |
| Seeds | `{0,1,2,3,4}` (seed_salt for Z/G; same held-out ids) |
| Index | JARVIS BM25 packs+uploads, 31 328 chunks |

Hyperparameters tuned **only on train** (`results/tuned_params.json`).

## Held-out metrics (mean over 5 seeds)

| Config | Pack acc | Recall@3 | Hybrid acc | Intent acc | Latency ms | AUROC (pack) | ECE (pack) |
|--------|---------|----------|------------|------------|------------|--------------|------------|
| **C1 existing** (JARVIS pack_router) | **0.583** | **0.583** | **0.583** | 1.000 | 98.0 | 0.095 | 0.422 |
| C2 graph_ppr | 0.250 | 0.472 | 0.472 | 1.000 | 97.7 | 0.173 | 0.595 |
| C3 yz | 0.250 | 0.472 | 0.472 | 1.000 | 99.9 | 0.259 | **0.201** |
| C4 yzg | 0.189 ±0.027 | 0.428 ±0.028 | 0.428 | 1.000 | 98.7 | 0.263 | 0.237 |
| Ctrl-Z yz_zrand | 0.250 | 0.472 | 0.472 | 1.000 | 104.6 | 0.268 | 0.249 |
| Ctrl-Y softmax | 0.250 | 0.472 | 0.472 | 1.000 | 101.8 | 0.280 | 0.749 |

RSS peak ≈ **714 MB** (dominated by BM25 index; routers add negligible RAM).

Intent accuracy is **tied at 1.0** because all configs share the same keyword intent head on this small labeled set (not a Y/Z/G win).

### Contrasts vs existing (seed 0, paired)

| Config | Δ pack acc [95% boot CI] | McNemar p | Δ recall@3 [CI] | McNemar p |
|--------|--------------------------|-----------|-----------------|-----------|
| graph_ppr | −0.333 [−0.50, −0.17] | 4.9e-4 | −0.111 [−0.22, 0.00] | 0.22 |
| yz | −0.333 [−0.50, −0.17] | 4.9e-4 | −0.111 [−0.22, 0.00] | 0.22 |
| yzg | −0.417 [−0.58, −0.25] | 6.1e-5 | −0.167 [−0.31, −0.03] | 0.07 |
| yz_zrand | −0.333 [−0.50, −0.17] | 4.9e-4 | −0.111 [−0.22, 0.00] | 0.22 |
| softmax | −0.333 [−0.50, −0.17] | 4.9e-4 | −0.111 [−0.22, 0.00] | 0.22 |

## Primary win criteria (prereg)

Need C3 or C4 ≥ existing **+0.03** pack or recall@3, ≥ Ctrl-Y, and Bonferroni-corrected McNemar p&lt;0.05 (m=4).

| | pack_win | recall_win | beats_existing |
|--|----------|------------|----------------|
| yz | **false** | **false** | **false** |
| yzg | **false** | **false** | **false** |

### Verdict: **DO_NOT_INTEGRATE**

Do **not** put Y/Z/G into the main JARVIS reasoning pipeline on the basis of this run.

## What actually happened (failure analysis)

1. **Existing wins on hand rules, not on soft scores.**  
   `pack_router`’s `define → dictionary` and `factish → uploads` shortcuts correctly save many items where raw BM25 mass prefers `books` (long literature/history passages). On test, existing was right and softmax wrong on **12/36** items for that reason alone. Train pack acc: existing **0.714** vs softmax/yz **0.369**.

2. **Y ≈ Z-rand ≈ softmax on argmax.**  
   On all 36 test questions (seed 0), YZ and softmax chose the **same pack**. ZBit bias and YBit amplitude adjustment did not flip any decision vs plain softmax over the same evidence. Matched-variance Z control identical on pack/recall point estimates.

3. **GGraph hurt.**  
   Mixing G influence (2-D even/odd mass from a hashed seed on a random DAG) dropped pack acc **0.250 → 0.189**. Consistent with the known bottleneck: two numbers cannot carry useful multi-pack routing structure.

4. **Ordinary PPR ≈ softmax.**  
   After fixing a naive corpus PPR that collapsed to always-`books`, a pack-affinity PPR with sharp evidence teleport matched softmax (0.250). Graph smoothing did not beat heuristics.

5. **Calibration.**  
   YZ had the best ECE (**0.201**) but poor AUROC (~0.26). Existing confidence (raw mass fraction) is **anti-calibrated** (AUROC 0.095). Abstain-τ tuned on train collapsed to τ=0 for winners (no useful abstain tradeoff on this split).

## Fairness notes

- Same BM25 index, same questions, same extractive hybrid scorer as chat_rag.  
- No LM decode in this bench (router owns pack selection; gen is weak per `full_eval.md`). End-task proxy = retrieval hit / hybrid hit under the chosen pack.  
- Controls required by prereg are reported.  
- Classical only — no quantum claim.

## Files

| Path | Role |
|------|------|
| `PREREG.md` | Locked design / win criteria |
| `build_dataset.py` / `data/questions.jsonl` | Expanded labeled set |
| `routers.py` | C1–C4 + controls |
| `run_benchmark.py` | Tune + multi-seed eval |
| `results/summary.json` | Machine-readable totals |
| `results/details_*_seed0.json` | Per-question seed-0 traces |
| `lib/primitives/` | Copied Y/Z/G (classical) |

## Next experiments (only if pursued)

- Attach Y/Z **on top of** existing factish/define rules (re-rank among remaining packs) — not tested here.  
- Richer G state than 2-D even/odd before any memory-routing claim.  
- Larger intent set with non-keyword features (otherwise intent stays saturated).
