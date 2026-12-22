# NEURON-3 experimental design (DESIGN ONLY — do not run)

**Status:** Design written after NEURON-2 audit reproduction **succeeded**.
**Do not launch** until the user explicitly approves a run.
**No QPU. No external API models.**

## Provenance gate
- NEURON-1 / NEURON-2 frozen at `frozen/neuron1_v1` and `frozen/neuron2_v1` (read-only).
- Audit: `neuron2_audit/AUDIT.md` — accuracy fields reproduced exactly; false-recall lead survives as a point estimate (conn 16.4% vs exact 23.6%; question-level 95% CI on difference excludes 0; seed-level permutation p≈0.13 with n_seeds=5).
- NEURON-3 must not modify frozen baselines or NEURON-2 originals.

## Scientific question
**Why do connections help?** Specifically: do they reduce *confident wrong answers* by encoding real relationship structure (and boundaries), or by a similarity / label artifact?

## Architectures (five versions)

| Version | Connection design | What it isolates |
| ------- | ----------------- | ---------------- |
| **A** | Normal connections (NEURON-2 `3_neuron_conn` recipe) | Full proposed mechanism |
| **B** | Randomized connections (same degree sequence / same edge count, endpoints shuffled) | Topology vs mere density of links |
| **C** | Incorrect relationship labels (real edges kept, relation types / endpoint semantics scrambled) | Correct wiring vs correct labels |
| **D** | Confidence-weighted connections (edge weight ∝ source confidence / agreement / recency) | Binary graph vs graded strength |
| **E** | Boundary-aware typed edges | Distinguishing proposed / disproved / supported / supersedes / unrelated-similar / uncertain-source |

### Version E — typed edge vocabulary
Every edge must carry exactly one type:

| Type | Meaning |
| ---- | ------- |
| `proposed` | Claim introduced, not yet settled |
| `disproved` | Later evidence rejects an earlier claim |
| `supported` | Later evidence backs a claim |
| `supersedes` | Newer value replaces an older one for the same entity/attr (outdated→current) |
| `unrelated_similar` | Surface similarity without a factual link (hard negative) |
| `uncertain_source` | Link asserted but provenance weak / conflicting sources |

Retrieval / abstention rules for E:
- Prefer `supported` / `supersedes` over `proposed`.
- Never answer from a `disproved` target as if it were current.
- If only `uncertain_source` edges support an answer, **abstain** (or answer with low confidence that counts as abstain under the utility score).
- `unrelated_similar` neighbors are excluded from answer aggregation (boundary).

## Relation-discrimination probe (required)
Separate from QA, score whether the memory graph can classify held-out pairs:

1. Related (true associative link)
2. Contradictory (disproved / mutual exclusion)
3. Similar-but-unrelated (distractor twin)
4. Outdated (superseded value)
5. Uncertain source

**Metric:** macro-F1 + calibration of confidence; report confusion matrix.
This tells us whether NEURON learns **relationships** or only **similarities**.

## Baselines (carry forward, equal budgets)
1. Exact search + zstd (corrected native storage accounting)
2. RAG (TF-IDF + SVD) — local only
3. NEURON A–E as above

Storage pad-to-cap and retrieve-byte caps as in NEURON-2. **Native bytes = uncapped stored size** (do not subtract pad).

## Metrics
- Correct answers
- Confident wrong answers (false recall) — primary
- Appropriate abstentions
- Multi-hop (≥3) recall
- Storage overhead (native bytes, bytes/correct fact)
- Relation-discrimination F1 (versions A–E)
- Forgetting / interference after +1000 memories (optional replication of NEURON-2 H4)

Utility score unchanged: +1 correct, 0 abstain (when gold isn't ABSTAIN), −2 confident wrong; ABSTAIN gold scoring as in NEURON-2.

## Data & no-leakage split
- Prefer real conversation logs if available; else expand the research-markdown corpus with **held-out files** never used to hand-curate facts.
- **Question construction split:**
  - Fact / edge construction may use corpus train files only.
  - Test questions and discrimination pairs come from held-out files + paraphrases generated with a seed frozen before evaluation.
  - Assert no test question string appears in the memory blob (same leakage check as NEURON-2).
- Multiple random seeds (≥20) for QA; report macro-over-seeds and micro-over-questions.

## Sample size / power (7 pp false-recall difference)
Target: detect a **7 percentage-point** false-recall difference (e.g. 23.6% → 16.6%) at two-sided α=0.05.

Using NEURON-2 rates p₁=0.236, p₂=0.166:

| Design | Power | Approx. n (questions per compared pair) |
| ------ | ----- | -------------------------------------- |
| Unpaired two-proportion | 80% | **~511** |
| Unpaired two-proportion | 90% | **~684** |
| Paired (upper bound using p₁+p₂−2p₁p₂) | 80% | **~518** |

**Recommendation:** ≥**600 test questions** total across seeds (e.g. 20 seeds × ≥30 test questions), with a preregistered paired permutation test on question-level false-recall indicators for A vs exact and A vs B/C.
NEURON-2 had n=55 test questions (11/seed × 5); underpowered for confirmatory claims (seed-level p≈0.13).

Observed NEURON-2 McNemar discordant count: 4 / 55 — use this to refine paired power in the prereg before launch.

## Ablation readouts (what would convince us)
- **A ≫ B** on false recall → structure matters, not just edge count.
- **A ≫ C** → labels/semantics matter, not just topology.
- **D ≥ A** → weights help; **D ≈ A** → binary edges enough.
- **E ≫ A** on false recall *and* on relation-discrimination F1 → boundaries are the mechanism.
- If A≈B≈C on QA but E wins discrimination only, connections help representation more than answer aggregation.

## Deliverables before any launch
1. `PREREG.md` with locked seeds, n targets, scoring, and accept/reject rules for each version.
2. Code hash recorded at prereg time.
3. Separate output dir `neuron3/` (never write into frozen/).
4. Per-question logs from day one (lesson from NEURON-2 audit).

## Explicit non-goals
- No IBM QPU time.
- No claim of biological neurons.
- No silent patching of results; corrections go to `*_corrected.json` with provenance.

---
# Amendment 1 — implementation decisions locked before the full run
**Dated:** 2026-11-05 (America/New_York, UTC-5), written before the 20-seed run.

Run authorized by the user ("go", t495u). Design text above is copied verbatim from `../NEURON3_DESIGN.md`.

**Disclosure:** a 1-seed smoke test (seed 0) was run to check timing/plumbing. It showed the exact-search
baseline retrieved the source chunk for only 5/18 answerable questions because it lacked NEURON-2's parsed
entity/attr cue boosts. Those boosts (NEURON-2 recipe: +5 entity, +5 attr, project hint) were added to exact
search, and cue tokens to RAG, *before* locking. No other change was made after seeing smoke output. Seed 0 is
included in the final run (smoke outputs overwritten).

Deviations / interpretations of the design:
1. **Data.** No real chat logs on the box. Corpus = research markdown (RESULTS/PREREG/audit etc.) under
   /workspace/{ibmq,flybrain,jarvis,fbsc_tests}, **excluding all /jarvis/neuron/** (self-reference and frozen duplicates).
2. **Facts are auto-extracted** from markdown tables (row label = entity, column header = attribute, first number in
   cell = value) instead of NEURON-2's 32 hand-curated facts — needed to reach ≥600 test questions. Nothing is hand-curated.
   Cells with ~, ≈, ?, est, approx, TBD, pending, prelim, unverified, or any fact from a PREREG file = *uncertain source*.
3. **No-leakage split.** Per seed, files are split 50/50 by hash(seed, path). Test questions and probe pairs come only
   from held-out files; dev questions only from train files. The memory systems ingest all files (a memory must
   contain the fact to answer it); the edge-building *rules* are fixed code, not tuned on test data. Leakage check:
   no test question string occurs in the memory blob (asserted).
4. **Question kinds:** exact, distractor (same entity+attr exists in another project with a different value),
   latest (outdated values present), conflict (different values, no way to pick → gold ABSTAIN),
   uncertain (only uncertain-source support → gold ABSTAIN), multi_hop_3 (project → entry identified by a sibling
   value → target attribute in a different chunk). ≤10 per kind per seed; 20 seeds (0–19).
5. **Queries are pre-parsed** (project, entity, attr; for multi-hop: sibling attr/value, no entity) and given to every
   system equally, as in NEURON-2. The kind/gold is never given to systems.
6. **Answer matching** is exact after 4-significant-figure normalisation (stricter than NEURON-2's ±1.5%).
7. **Architectures.** A: untyped NEURON-2-style edges (in_project, same_row, agrees, updates, contradicts, cross-project
   same_ea twins counted as related evidence); reader drops superseded facts, abstains on contradicts.
   B: same edges/labels, fact-edge endpoints shuffled (stub shuffle, same count/degree). C: real endpoints, fact-edge
   labels permuted. D: A + weights (uncertain ×0.3, agreement boost), stricter abstain threshold.
   E: typed edges (supported, supersedes, contradicts, unrelated_similar, uncertain_source, proposed) with the design's
   rules. Exact search and RAG use a shared flat reader (project match + count, newest date for "latest").
8. **Equal budgets:** retrieve-byte cap = max over systems of mean bytes read on dev; storage padded to the largest
   system. Native bytes = uncapped stored size; asserted native>0, pad≥0, native+pad=capped.
9. **Stats:** question-level paired sign-flip permutation **clustered by fact group** (same group can recur across
   seeds), 10,000 perms; cluster bootstrap 95% CIs. Primary family (Holm): false recall A vs exact, A vs B, A vs C.
   Secondary family (Holm): D vs A, E vs A, A vs RAG. Accept rules: H1–H3 supported if A lower and Holm p<0.05;
   H5 (boundaries) supported if E false recall < A (Holm p<0.05) AND probe macro-F1(E)−F1(A) ≥ 0.10 with CI>0.
10. **Probe caveat:** gold relation labels come from the same extraction metadata (dates, projects, uncertainty
    markers) that E's typer uses, so E's probe advantage is partly by construction. Reported, not hidden.
11. Interference: +1000 synthetic table memories in synthetic projects; Δ accuracy on the same test questions.
