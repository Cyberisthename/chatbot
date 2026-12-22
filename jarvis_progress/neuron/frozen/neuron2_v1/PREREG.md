# NEURON-2 preregistration — Associative Memory Under Real-World Noise
**Written:** 2026-11-05 ~09:10 AM America/New_York (before any run)
**Follows:** `/workspace/jarvis/neuron/PREREG.md` (NEURON-1) and its RESULTS.md.
**Frozen script:** `run_neuron2.py` (sha256 recorded in `results/run_meta.json` at run time).
**Seeds / splits:** 0,1,2,3,4 (≥5). One frozen analysis script; no post-hoc metric changes.
**No QPU. No external API models.** Encoders = local TF-IDF + truncated SVD (numpy) and/or JARVIS `memory_rag.tokenize` / BM25 only.

## Chat / conversation logs
A box search for real user chat/conversation logs found none (only Onshape tutorial transcripts and chat *code*). Per task brief: treat each RESULTS/PREREG/audit markdown file as one "conversation" (file/session = conversation).

## Data sources (real records)
- `/workspace/ibmq/**/RESULTS.md`, `PREREG.md`, audit/recon files (qdr, eureka, qec_map, autocarto, qce_v1, nitrogenase_honest, top-level)
- `/workspace/flybrain/**/RESULTS*.md` (canonical tree; exclude kaggle `_stage` / duplicate copies)
- `/workspace/jarvis/**` reports (`neuron`, `tutor`, `yzg_router`)
- `/workspace/fbsc_tests/RESULTS.md`, `PREREG.md`
Dedup by content sha256. Chunk into paragraph/section memories with `{file, conversation_id, date, text}`.

## Curated conflict / update chains (must be extractable from sources)
- T2*: QDR X-only **75.6/75.64 µs** vs EUREKA joint-XY **80.50 µs** (same raw counts; fitter difference — RECONCILIATION.md)
- q45 detuning: QDR ≈0 → val job **−0.94 → +2.04 kHz** (recal) → A2 Block A **1.85** → Block B **1.50 kHz** (same epoch, no recal)
- Monthly QPU remaining: 547 → 474 (QDR) → 412 (EUREKA start) → 405 (after A1) → 397 → 389 (after JOB1) → **350** (chat accounting after CHSH overage)
- CET: indep NLL **nats 3.3288 = bits 4.8025**; CET test **4.4426** vs pairwise **4.4675** bits/shot
- CHSH: marrakesh hardware **2.701**; fez FBSC-prep **2.61±0.02**; ideal **2.828**
Also extract additional dated numeric facts from tables via regex for density.

## Fact graph
Nodes: `(entity, attribute, value, unit, date, source_file, memory_id)`.
Edges: `same_entity`, `updates` (same entity+attr, later date), `same_project`, `measured_on` (qubit↔backend), `contradicts` (same entity+attr, different value, different analysis).

## Questions (programmatic; paraphrase templates)
Built from a **held-out** fact-graph subset. Templates deliberately avoid source phrasing (measure Jaccard token overlap vs source memories; report mean/median).
Kinds:
1. **exact** — reworded single-fact value
2. **latest** — conflicting/updated attribute; gold = chronologically latest (or reconciliation-canonical when labeled)
3. **multi_hop_3** — needs ≥3 graph edges across ≥2 files (e.g. qubit→project→usage→remaining)
4. **distractor** — near-duplicate entity/attr; gold = correct specific value (wrong twin = false recall)
5. **abstain** — deliberately underspecified / ambiguous without date when multiple values exist; gold = ABSTAIN

**No leakage:** test (and their phrasing) never enter index construction, threshold tuning, or coordinate learning. **Dev split** only for abstain/confidence thresholds and CAM online updates. Test scored once.

Per seed: partition *facts* 60% train-index / 20% dev / 20% test (stratify by kind availability). All source *memories* are indexed (answers must be in the store); only question text and tuning labels are split.

## Systems (equal budgets)
1. `exact_zstd` — zstd-compressed corpus + exact/token search over decompressed text
2. `rag_tfidf_svd` — TF-IDF + truncated SVD (dim 128), top-k retrieve, reader
3. `neuron_conn` — episodic exact store + relation graph + spreading (NEURON with connections)
4. `neuron_nocon` — same episodic store, **no** graph edges / no spreading
5. `neuron_cam` — connections + learned coordinates (pull co-activated entities; CAM from NEURON-1 amend)
6. `neuron_cam_rand` — connections + **randomized** coordinates (same dim; no learning)

**Equal budgets (prereg):**
- Storage cap = max(system_i.stored_bytes) after build; systems below cap may pad with zeros (reported); systems above must truncate lowest-priority index rows until ≤ cap (deterministic by seed). Primary report uses **uncapped native bytes** AND **capped** accuracy.
- Retrieval-compute cap = max mean bytes_read_per_query across systems on a fixed 50-query probe; truncate retrieval lists so each system reads ≤ that many bytes per query (report both uncapped and capped).

## Metrics
- exact accuracy; multi-hop (≥3) accuracy; latest-value accuracy on conflicts
- abstention rate on abstain-gold items; false-recall rate = confident wrong / all scored
- **utility score:** +1 correct, 0 abstain, −2 confident wrong (mean per query)
- stored bytes; mean retrieval bytes read / query; wall ms / query (secondary)
- lexical overlap of test questions vs gold source memories (Jaccard)

## Interference test
After scoring, inject **1,000** new memories (real-like templated facts + near-duplicate distractors sharing entities/attrs with old facts). Re-score the **same** old test questions. Report Δ accuracy and Δ utility per system.

## Hypotheses (pre-registered)
- **H1:** `neuron_conn` utility ≥ `rag_tfidf_svd` utility on test in ≥4/5 seeds AND false-recall ≤ RAG + 2 pp.
- **H2:** `neuron_conn` multi-hop_3 accuracy ≥ `neuron_nocon` + 10 pp mean across seeds.
- **H3:** `neuron_cam` utility ≥ `neuron_cam_rand` in ≥4/5 seeds (learned coords help).
- **H4:** After +1000 memories, `neuron_conn` old-memory exact drop ≤ `exact_zstd` drop + 5 pp (interference resilience). Else NOT SUPPORTED.
Secondary (not hypothesis): native bytes vs accuracy tradeoff table.

## Null reporting
Any hypothesis failing its seed rule is labeled **NOT SUPPORTED**. Ceiling effects, empty multi-hop sets, or reader failures are disclosed. No QPU follow-up unless a quantum-style arm (none in this run) wins classically first.
