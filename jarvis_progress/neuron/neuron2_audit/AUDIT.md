# NEURON-2 AUDIT

**Reproduction succeeded:** `True`
**Script sha256:** `5f3beb4880b9bca0d4c157761941cd9fd60dd3a9ab0c2aef03646636be318cae` (matches original run_meta)
**Questions identical across 2 dumps:** `True`
**Corpus match:** `True` (130 files, 1036 memories, 32 facts, 69 edges)
**Accuracy-field discrepancies vs original rows:** 0

## Storage bug (plain words)

Each system stores some number of real bytes (the true native size). For a fair comparison, every system was padded up to the same storage_cap (the size of the largest system, RAG). The pad_bytes field is how many fake padding bytes were added: pad = storage_cap - true_native. The bug was that the code then recorded stored_bytes_native = true_native - pad_bytes. That subtracts the padding a second time from the already-uncapped size, so you get a large negative number: seed-0 exact search showed -3185270 (= 241676 true native, minus pad 3426946 again… actually true_native - pad = (capped - pad) - pad = capped - 2*pad). Utility, accuracy, false recall, abstain rates, and bytes-read were computed from answers only — they never used stored_bytes_native. So the bug affected ONLY the storage/native-bytes columns and the RESULTS table display of native bytes. It did NOT change which answers were right or wrong.

- Bug formula: `stored_bytes_native = stored_bytes - pad_bytes  # but stored_bytes was already uncapped native`
- Correct formula: `stored_bytes_native = stored_bytes  # uncapped; or equivalently capped - pad`
- Affected accuracy/utility/false-recall? **No** — only storage columns.
- Seed-0 original native was `-3185270`; true native = capped − pad = `241676`.
- `summary_corrected.json` is a post-hoc rewrite (native = capped − pad); originals preserved.

## Original vs reproduced vs recomputed (false recall)

| System | Original summary.json | summary_corrected.json | Reproduced agg | Recomputed macro (from per-q) | Recomputed micro |
|---|---:|---:|---:|---:|---:|
| 1_exact_zstd | 23.6% | 23.6% | 23.6% | 23.6% | 23.6% |
| 3_neuron_conn | 16.4% | 16.4% | 16.4% | 16.4% | 16.4% |

## False-recall lead: NEURON+conn vs exact

- **Effective n (questions, paired):** 55
- **Effective n (seeds):** 5
- **Macro (seed-mean) rates:** conn 16.4% vs exact 23.6%
- **Micro rates:** conn 16.4% vs exact 23.6%
- **Seed-level paired diff (conn−exact):** -0.073 (95% bootstrap CI [-0.091, -0.036], n=5)
- **Question-level paired diff:** -0.073 (95% CI [-0.145, -0.018], n=55)
- **Permutation p (seed-level, two-sided):** 0.1266
- **Permutation p (question-level, two-sided):** 0.1270
- **McNemar discordant counts:** conn-only-wrong=0, exact-only-wrong=4

## Verdict

Reproduction **matched** the original on all accuracy/utility/false-recall fields.

The false-recall lead **survives as a reproduced point estimate**: conn 16.4% vs exact 23.6% (seed-level perm p=0.127, question-level perm p=0.127). With only 5 seeds and ~11 test questions/seed this is a promising signal, not yet confirmatory.

## Discrepancies

No accuracy/utility discrepancies between original `rows.json` and reproduced rows.

Storage columns intentionally still use the original buggy native formula in reproduced rows (plus audit-only `stored_bytes_true_native`).

## Files
- `run_neuron2.py` — original hash 5f3beb48…
- `run_audit_wrapper.py`, `DIFF_NOTES.md`, `analyze_audit.py`
- `results/questions_dump_{A,B}.json`, `question_identity.json`, `questions_by_seed.json`
- `results/per_question.json`, `rows.json`, `summary.json`, `interference.json`, `analysis.json`

## Storage drift note (exact zstd only)
Reproduced `stored_bytes_true_native` for exact search was **241716** vs original implied **241676** (+40 bytes).
NEURON system native sizes matched exactly (177039 / 176664 / 177663). RAG capped size matched (3668622).
File path list, memory count, fact count, and **all accuracy/utility/false-recall fields matched exactly** (0 discrepancies).
The +40-byte drift therefore did not affect the scientific conclusions; it only shifted the already-buggy native display for exact search (buggy native moved from -3185270 to -3185190). Likely cause: a post-run edit to some corpus file's bytes that did not change chunk count or answerable facts (path list unchanged at 130 files).

## Per-question artifacts
- `results/questions_by_seed.json` — every train/dev/test question (seed, split, type, text, gold, source files)
- `results/per_question.json` — every system answer with confidence/abstain and correct/false/abstain flags
- `results/questions_dump_{A,B}.json` — two independent question generations (identical fingerprint)
- `results/analysis.json` — machine-readable stats, CIs, permutation tests

