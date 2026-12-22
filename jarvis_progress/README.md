# JARVIS progress, December 2026 upload

This folder holds the JARVIS work from the box (Nov 2 – Nov 18, 2026) that was not already on \`main\`.
Everything here is new. No existing file on \`main\` was changed. The earlier JARVIS uploads on \`main\`
(\`brain_experiments/jarvis_chat_rag/\` and \`brain_experiments/jarvis_yzg_router/\`, from PR #165) are left as they are.
Later versions of those two folders are copied here under \`chat_rag/\` and \`yzg_router/\`.

Every verdict below is copied from that experiment's own results file, which is linked next to it.

## Verdicts

| Experiment | Verdict (from its own results file) | Source |
|---|---|---|
| medium_v3 eval (Nov 2) | 319M medium_v3 val loss 3.2063 vs base 97.7M reported 3.135, so medium is still slightly worse on this metric. | [eval_medium_v3/REPORT.md](eval_medium_v3/REPORT.md) |
| Y/Z/G router | **DO_NOT_INTEGRATE**. The existing pack router beat the Y/Z/G configs. | [yzg_router/RESULTS.md](yzg_router/RESULTS.md) |
| chat_rag reason/sort, shadow E-auto | The reason mode scored 1.000 on the 30Q set but 0.733 on jarvis_notes. Shadow E-auto scored 0.733, behind hybrid 0.900. The default is unchanged. | [chat_rag/results/reason_eval.md](chat_rag/results/reason_eval.md), [chat_rag/results/shadow_eval.md](chat_rag/results/shadow_eval.md) |
| NEURON-1 | H1 SUPPORTED (trivially). H2 NOT SUPPORTED. | [neuron/RESULTS.md](neuron/RESULTS.md) |
| NEURON-2 | H1 SUPPORTED, H2 NOT SUPPORTED, H3 tie only, H4 SUPPORTED. | [neuron/neuron2/RESULTS.md](neuron/neuron2/RESULTS.md) |
| NEURON-3 | H1 NOT SUPPORTED (did not replicate). H2, H3, H5 SUPPORTED. | [neuron/neuron3/RESULTS.md](neuron/neuron3/RESULTS.md) |
| NEURON-4 / NEURON-5 | Primary hypothesis supported: True (each). | [neuron/neuron4/RESULTS.md](neuron/neuron4/RESULTS.md), [neuron/neuron5/RESULTS.md](neuron/neuron5/RESULTS.md) |
| NEURON-4 QPU pilot (sim only) | Recommends not spending QPU time. Classical brute force finds the exact optimum in under 1 s. | [neuron/neuron4_qpu/RESULTS.md](neuron/neuron4_qpu/RESULTS.md) |
| NEURON-6 | Design frozen only. No benchmark lock, no human review, no scored run on the box. | [neuron/neuron6/PREREG_DRAFT.md](neuron/neuron6/PREREG_DRAFT.md) |
| NEURON reason | **NOT SUPPORTED** under the locked win rule. | [neuron/reason/RESULTS.md](neuron/reason/RESULTS.md) |
| NEURON-7 compositional (HSR) | **SUPPORTED** under the locked win rule. | [neuron/neuron7_compositional/RESULTS.md](neuron/neuron7_compositional/RESULTS.md) |
| NEURON-8 callosum | **SUPPORTED** on a restricted structured probe. | [neuron/neuron8_callosum/RESULTS.md](neuron/neuron8_callosum/RESULTS.md) |
| NEURON-10 quantum reasoning (audit) | No QPU spend recommended. | [neuron/neuron10_qreason/RESEARCH.md](neuron/neuron10_qreason/RESEARCH.md) |
| NEURON-11 understanding | **INCONCLUSIVE** (prereg wording: NOT SUPPORTED). | [neuron/neuron11_understanding/RESULTS.md](neuron/neuron11_understanding/RESULTS.md) |
| NEURON-12 acquisition | 0.949 (94/99) vs the JARVIS-2 learner 0.455. | [neuron/neuron12_acquisition/RESULTS.md](neuron/neuron12_acquisition/RESULTS.md) |
| Tutor pilot | **NOT SUPPORTED** (H1). Do not scale to 319M yet. | [tutor/RESULTS.md](tutor/RESULTS.md) |
| JARVIS-1 integration | First milestone met within the limits of local knowledge. Not a general assistant. | [jarvis1_integration/RESULTS.md](jarvis1_integration/RESULTS.md) |
| JARVIS-2 conversation | Held-out 186/200 (0.930), 4 confident-wrong (3.0% of answered). Still narrow and rule-based. | [jarvis2_conversation/RESULTS.md](jarvis2_conversation/RESULTS.md) |
| JARVIS-3 smarter | Passed the main deployment gate and went live. The opinion module failed its consistency gate and is OFF. | [jarvis3_smarter/RESULTS.md](jarvis3_smarter/RESULTS.md) |
| JARVIS-4 understanding | Went live. Accuracy went from 35.60% (J3) to 81.60%, and CWR over all questions from 10.06% to 1.89%. | [jarvis4_world/RESULTS.md](jarvis4_world/RESULTS.md) |
| JARVIS-4 library hookup | **NOT deployed**. It failed the wrong-answer gate (11 vs 8). | [jarvis4_world/library_hookup/RESULTS.md](jarvis4_world/library_hookup/RESULTS.md) |
| JARVIS-5 context | Went live (rules variant). Conversation target accuracy went from 30.33% (J4) to 98.00%. The local classifier stayed off. | [jarvis5_context/RESULTS.md](jarvis5_context/RESULTS.md) |
| Own-model assessment | The raw 319M model showed echoing, role confusion and incoherence: "not a usable chatbot yet". | [own_model_assess/REPORT.md](own_model_assess/REPORT.md) |
| JARVIS-6 own voice / cooldown | The raw 319M model went live on \`/raw\` (step 14500, then cooldown step 17681). It is not chat-trained, and its replies are unverified. | [jarvis6_ownvoice/LIVE_STATUS.md](jarvis6_ownvoice/LIVE_STATUS.md), [jarvis6_cooldown/LIVE_STATUS.md](jarvis6_cooldown/LIVE_STATUS.md) |
| JARVIS-7 | All three candidates **FAIL/OFF**. | [jarvis7_better/RESULTS.md](jarvis7_better/RESULTS.md) |
| JARVIS-8 SFT-800 voice | **FAILS the deploy gates**. Not deployed. | [jarvis8_sft_voice/RESULTS.md](jarvis8_sft_voice/RESULTS.md) |
| JARVIS-9 guard | **FAIL**. Not deployed. The worker never finished a draft within the budget, so 0 of 49 voice drafts were accepted. | [jarvis9_guard/RESULTS.md](jarvis9_guard/RESULTS.md) |
| JARVIS-10 SFT3 voice | **NOT promoted**. Gate 1 failed (natural 36 = 36) and gate 4 failed (p95 0.763 s > 0.700 s). | [jarvis10_sft3/RESULTS.md](jarvis10_sft3/RESULTS.md) |
| Human SFT (SFT-800) | Training complete, best step 800, assistant val CE 2.442. Promotion needs staging, regression gates and review. | [checkpoints_summaries/sft800_train_summary.json](checkpoints_summaries/sft800_train_summary.json) |
| SFT2 | No SFT2 results file is on the box, so no verdict is recorded here. | – |
| SFT3 | Training gates recorded in train_summary. It was not promoted as a voice (see JARVIS-10). | [kaggle_upload/sft3/results/jarvis_human_sft3_output/train_summary.json](kaggle_upload/sft3/results/jarvis_human_sft3_output/train_summary.json) |
| DISTILL-1 / DISTILL-2 | No student was eligible (\`eligible: False\` for every student). | [kaggle_upload/distill1/results/train_summary.json](kaggle_upload/distill1/results/train_summary.json), [kaggle_upload/distill2/results/train_summary.json](kaggle_upload/distill2/results/train_summary.json) |
| DISTILL-3 | **Not eligible**. E2 failed (r1_test 2.602 vs limit 2.5635). | [kaggle_upload/distill3/RESULTS.md](kaggle_upload/distill3/RESULTS.md) |
| DISTILL-4 (student D12, 168M) | Kaggle eligibility E1–E4 PASS. Local staging: **Gate 1 FAIL** (natural 21 = 21). **NOT promoted.** Only 3 of 32 voice drafts were accepted. | [kaggle_upload/distill4/results/RESULTS.md](kaggle_upload/distill4/results/RESULTS.md), [kaggle_upload/distill4/STAGING.md](kaggle_upload/distill4/STAGING.md) |

## Left out on purpose
- Model weights and checkpoints (\`.pt\`), \`.npy\`/\`.npz\`/\`.pkl\`/\`.joblib\` arrays, sqlite databases, zip archives, and duplicate copies of the tokenizer.
- Raw source dumps and knowledge data (Simple English Wikipedia XML, Wikidata JSON, SQuAD, dialogue corpora, knowledge cards, the WordNet dictionary) and the fair-eval corpus excerpts.
- Per-session chat logs (\`logs/**/sessions/\`), taught-fact and opinion stores, \`.pid\` files, \`ops/ngrok.yml\`, ngrok logs, virtualenvs and vendored Python packages.
- \`neuron/neuron4_kaggle/\`, which is a bundled copy of the whole workspace.
- Invalidated runs, local test fixtures, and files over 2 MB (J5 train/validation data, three human-source datasets, one NEURON reason per-question file).
- Third-party license texts copied from datasets.
