# Current next steps — cooldown + human-target SFT, no Kaggle run started

Updated November 09, 2026, 11:36 AM ET (America/New_York). **This supersedes the blind eight-hour continuation recipe**, preserved as `NEXT_STEPS_PRE_COOLDOWN.md`. Detailed exact UI instructions: `/workspace/jarvis/kaggle_upload/UI_INSTRUCTIONS.md`.

## 1. The owned base is already live, opt-in

Same public link: https://borrowing-cackle-studio.ngrok-free.dev

- `/raw`: directly talk to owned 319M step14500 (pretrained from scratch, **not chat-tuned**). Tagged `[raw 319M]`; 60-token cap, repetition/next-user cutoff, ~10s timeout. It is deliberately UNVERIFIED and does not teach memory or execute actions.
- `/voice own`: conservative guarded chitchat experiment, <=40 tokens and <=4s; factual/math/teaching remains J5. Current model drafts fail the bounded nonfactual gate, so all tested guarded attempts fall back to J5. Do not misrepresent fallback prose as own-model output.
- `/jarvis` or `/voice off`: native J5 behavior for that session; OFF by default.
- Final normal HTTP regression: **38/38**; raw **8/8**, max 3.091s. Frozen67 files unchanged. Public OAuth302 unchanged; ngrok/watchdog never stopped or reconfigured.
- Rollback: `/workspace/jarvis/jarvis5_context/.venv/bin/python /workspace/jarvis/jarvis6_ownvoice/ops/rollback.py`. It prewarms/tests native J5 and preserves CURRENT persistent facts; never touches the tunnel. Do not blindly rerun the one-shot deploy script on occupied worker port8106.

## 2. Upload package READY locally (private web UI only)

| Artifact | Exact bytes | SHA-256 |
|---|---:|---|
| `/workspace/jarvis/kaggle_upload/jarvis-medium-resume_UPLOAD.zip` | 4,502,096,915 | `2fee611349ac0356a1aeb85055270c677c09b59662b5be5d4f8d2ce6a0831e4f` |
| `/workspace/jarvis/kaggle_upload/jarvis-human-sft_UPLOAD.zip` | 7,836,115 | `fea5ce9feeba075733a86d81069e9998e0e046502dd2ab107277d3b7d58d5e1c` |
| `/workspace/jarvis/kaggle_upload/jarvis_medium_continue.ipynb` | 33,296 | `21eb929ad76153d8847d826861813d90e2a6dfb43a155463e4f08db37ccd8334` |
| `/workspace/jarvis/kaggle_upload/jarvis_medium_human_sft.ipynb` | 35,448 | `1f6e4fb82569f41b3526ce7fcd4d8e17ef6a03a1b72b8f90f0d5631ba0f22ce7` |

Only upload the clean ZIPs, **not recursive folders**: system snapshot artifacts are excluded. Resume ZIP contains full step14681, historical best14500, own16k BPE, config, hashes and eval artifacts; NO duplicate train/val arrays. Reuse existing **lanneryen/jarvis-data-medium**.

Create private datasets **lanneryen/jarvis-medium-resume** and **lanneryen/jarvis-human-sft** using their corresponding clean ZIPs. Both notebooks are fresh/self-contained; do NOT attach stale code ZIPs. Python, **GPU T4 x2**, **Internet OFF**; each trainer deliberately uses cuda:0 only, not DDP. Check actual account quota/session limit in the UI. Standard Torch/NumPy/tokenizers required; missing dependency fails closed, no model download/API token minting.

## 3. Stage1: <=3.75h total continued pretraining + cosine cooldown

Import `jarvis_medium_continue.ipynb`; attach private resume + existing medium-data datasets. Default RUN_TRAINING=False is preflight only. Actual launch is a separate browser action; none performed here.

Full source checkpoint `/workspace/jarvis/checkpoints/medium_v3/step_14681/step_14681.pt`: model/global14681, all292 Adam states with counter14679, LR1.5e-4, betas.9/.95, wd.1 and scaler2097152 are preserved. The two AMP-skipped updates must NOT be repaired. Old RNG/sampler/scheduler/pending gradients were never saved, so **optimizer-preserving continuation, NOT bit-exact replay**. New sampler and cooldown policy are explicit; latest saves future RNG/sampler/schedule/args at optimizer boundaries. The provided notebooks do not generically restore arbitrary future checkpoints.

Batch2 x accum16 x ctx512; up to3000 extra counter steps (~49.15M token presentations). Stable first~80%, then cosine from1.5e-4 toward1.5e-6; wall-budget progress forces cooldown even if throughput falls. Preserve ten minutes for final eval/save. Near-end evals make patience reachable after >=98% cooldown; severe fair regression/nonfinite/state mismatch aborts earlier. Save only **best weights + latest full state**, with atomic CRC/structural validation and disk checks, not dozens of multi-GB checkpoints.

Budget around the current **~3.21 old-val CE**; no defensible improvement forecast exists. Success target: beat historical **3.206347** with no meaningful fair-BPB degradation. It may plateau or worsen; preserve historical best. Closing this budget stage is NOT completing general language pretraining: ~240.5M previous token presentations (~.75 tokens/parameter) is extremely small for319M.

Outputs `/kaggle/working/jarvis_medium_output`: best.pt/latest.pt, metrics.jsonl, train_summary.json, old validation + fixed32 BPB, fixed10 prompts x two temperatures, tokenizer/fair/prompts. Samples are from latest and are **evaluation only, never targets**.

## 4. Stage2: human-only conversation + grounded-response SFT

Import `jarvis_medium_human_sft.ipynb`. Attach exactly ONE successful saved **Stage1 notebook output**, **jarvis-human-sft**, and existing **jarvis-data-medium** (legacy evaluation). It requires completed CPT lineage and matching best checkpoint/data hashes; local fixture cannot enable training.

Curated **14,417** literal human targets: **12,977 train /697 val /743 test**. Training sources: Taskmaster7258, OASST2748, Dolly337, SQuAD2634. Grounded train examples **2971 /22.9%**. Whole tree/conversation/article/context split plus long normalized-input duplicate components. Semantic near-duplicate removal is NOT claimed.32 fair WOz IDs reserved; it is a known regression/dev set, not sealed final-test evidence.

Format: `FACTS / optional HISTORY / USER / JARVIS`; only exact human assistant target+EOS receives loss. **User/history/FACTS/padding masked** with correct next-token shift. Literal extractive Dolly/SQuAD spans are retained in context; no invented expanded answers/refusal targets. **Zero persona examples**, because no independently human-authored JARVIS lines were supplied. Do not use bot-drafted or edited model-generated prose as a substitute for human-only targets.

Intentionally fresh SFT AdamW LR3e-5, wd.01, betas.9/.95; 3% warmup + cosine. Maximum two epochs (~812 effective32-example steps, ~13.29M padded input tokens /788,874 assistant loss tokens), usually **~1–2.5h**, with **3.75h total hard stage budget**. Small pilot: do not oversample to fill eight hours. Combined caps<=7.5h plus UI/setup; T4x2 allocation is not a two-GPU speedup, and account quota was not verified.

Select best only if assistant-dev CE improves AND oldCE<=baseline+.25 and fairBPB<=baseline*1.05; severe degradation stops. These heuristic gates are not factuality guarantees. If nothing passes, best stays the unchanged CPT reference. End eval includes old loss,32 BPB, held-out assistant test CE and fixed prompts; latest/best explicitly distinguished. No auto-promotion to live.

### License/human-provenance limits

- **OASST1 Apache2.0:** explicit synthetic=false / no model_name / not deleted / positive human review / English on targets AND ancestors; target rank0/unspecified, quality>=.5 and human spam/PII/inappropriate labels0. No model moderation scores. Metadata cannot prove absence of unmarked pasted AI text; human spot review needed.
- **Taskmaster1 CC BY4.0:** original written human self-dialogues, not ASR; false transaction confirmations/capability claims filtered mechanically.
- **Dolly15k CC BY-SA3.0:** human employees instructed not to use generative AI; context-based literal targets only, attribution preserved.
- **SQuAD2 CC BY-SA4.0:** human questions + human extractive spans, article attribution. Unanswerables skipped, not assigned invented refusal prose.
- Human authorship is NOT factual accuracy/safety. Some answers are role-play, opinions or source errors; inspect actual samples before launch. Exact source URLs/hashes, per-example targets/IDs/licenses and notices are bundled. Mixed/share-alike: private dataset Other/mixed, NOT CC0/Apache-only. No legal clearance of derived weights is asserted.
- DailyDialog noncommercial, PersonaChat uncleared, all synthetic corpora, generated samples, raw logs and reports excluded. Existing FineWeb-Edu/local CPT mixture reused by explicit brief; **per-page rights and human authorship not independently audited**, upstream Edu filtering involved a pretrained classifier. No new classifier/teacher used here.

## 5. Validation completed / remaining

- Final-source CPT **CPU non-updating preflight passed**, 70.76s: strict model/Adam/scaler + token arrays, oldCE 3.209558475, BPB 1.663223181.
- Stage2 **CPU non-updating original-best fixture passed**, 80.23s: all14417 human target/mask audits, oldCE 3.206337547, BPB 1.660586501, assistant-dev32 CE 3.588448077. This was NOT a completed cooldown or SFT run.
- Every notebook code cell compiles; training interlocks remain FALSE. Tiny synthetic-logit tests verify label shift and zero masked-prefix gradients; LR boundaries/monotonicity and tiny safe-metadata save/load pass. No owned-model backward/update was performed.
- Both clean ZIPs CRC + every member SHA verified. Hashes in UPLOAD_MANIFEST.json. System snapshot files excluded.
- **CUDA/backward/full-state GPU saves untested; no GPU on box. No web upload, Kaggle run, API token, third training session, pretrained load, external teacher or QPU.** Manual human-quality review and actual T4 preflight are still required.

## 6. Later integration/promotion gate

Review best AND latest samples for copying, role leakage, support, unsafe advice and generic task-assistant drift. A future chat-tuned serving adapter must use the trained FACTS/USER/JARVIS format, matching stop markers and short token budgets; current raw base prompt intentionally stays User/JARVIS. J5 retrieval/memory/math remains authority. Keep unsupported factual prose blocked; do not trust either a small LM or the old relevance verifier as a general semantic prover. Facts can remain native J5 entirely until deterministic grounded-span checks are separately validated. Re-run38 normal checks plus guarded/raw factual-leak checks for any later weight/prompt promotion.
