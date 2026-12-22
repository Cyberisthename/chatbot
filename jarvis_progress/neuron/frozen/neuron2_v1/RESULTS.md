# NEURON-2 results — Associative Memory Under Real-World Noise
**When:** 2026-11-05 09:48 AM America/New_York
**Prereg:** PREREG.md · **Script sha256:** `5f3beb4880b9bca0…` · **Seeds:** [0, 1, 2, 3, 4]
**Corpus:** 130 deduped conversations (markdown files), 1036 chunks, 32 curated facts.
**Chat logs:** No real user chat/conversation logs found on the box; each RESULTS/PREREG/audit markdown file is treated as one conversation.
**Test-question lexical overlap vs sources:** mean Jaccard 0.037, median 0.034.
**Equal budgets:** storage_cap=3668622 bytes (pad-to-cap); retrieve_cap=321099.0 bytes-read/query.

## Key numbers (mean over 5 seeds)

| System | Native bytes | Util | Acc | False recall | Abstain | Exact | Latest | Multi-hop 3+ | Bytes read/q | Δacc after +1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1_exact_zstd | 241676 | +0.236 | 70.9% | 23.6% | 14.5% | 84.0% | 80.0% | 60.0% | 11416 | +0.000 |
| 2_rag_tfidf_svd | 3668622 | -0.073 | 43.6% | 25.5% | 40.0% | 48.0% | 20.0% | 60.0% | 8612 | -0.055 |
| 3_neuron_conn | 177039 | +0.382 | 70.9% | 16.4% | 21.8% | 84.0% | 80.0% | 60.0% | 9436 | +0.000 |
| 4_neuron_nocon | 176664 | +0.218 | 69.1% | 23.6% | 16.4% | 80.0% | 80.0% | 60.0% | 9544 | +0.000 |
| 5_neuron_cam | 177663 | +0.382 | 70.9% | 16.4% | 21.8% | 84.0% | 80.0% | 60.0% | 9402 | +0.000 |
| 6_neuron_cam_rand | 177663 | +0.382 | 70.9% | 16.4% | 21.8% | 84.0% | 80.0% | 60.0% | 9424 | +0.000 |

## Hypotheses
- **H1** (neuron_conn util ≥ RAG, FM controlled): **SUPPORTED** (wins 5/5; mean false recall 16.4% vs RAG 25.5%)
- **H2** (connections help multi-hop ≥ +10 pp): **NOT SUPPORTED** (conn 60.0% vs nocon 60.0%)
- **H3** (learned coords ≥ random): **SUPPORTED as tie only** (learned == random on util/acc/false/hop/latest; coordinates moved nothing)
- **H4** (interference drop ≤ zstd+5 pp): **SUPPORTED** (conn Δacc +0.000 vs zstd +0.000)

## Plain-words verdict

On reworded real research memories (Jaccard overlap ~0.037 with sources), `3_neuron_conn` and CAM tied for best utility (+0.382) by cutting confident wrong answers (false recall 16.4% vs 23.6% for exact/zstd and no-connections). Accuracy matched exact search (~71%); RAG was worst (44% acc, negative utility). Connections did **not** improve 3+ hop accuracy over no-graph (both 60%). Learned coordinates were identical to randomized coordinates — CAM added no extra signal beyond the graph. After +1,000 distractor memories, exact/Neuron/CAM old-memory accuracy did not drop; RAG dropped ~5.5 pp. Storage: Neuron ~177 KB native vs Exact ~242 KB vs RAG ~3.7 MB (all padded to the same cap for fair retrieve). No real chat logs existed on the box; markdown RESULTS/PREREG/audit files stood in as conversations. **No QPU time was used.**

## Caveats
- Test set is small (~11 questions/seed); seed-to-seed swing is large (acc 55–100%).
- H3 'SUPPORTED' in the frozen script means ≥ (non-inferior); observed effect of coordinates is exactly zero.
- Original RESULTS table had a pad-accounting bug (native = stored − pad); corrected here to native = capped − pad.

## Files
PREREG.md, run_neuron2.py, results/{rows,interference,lex_overlap,summary,corpus_meta,facts,run_meta,run_log}.json/.txt
