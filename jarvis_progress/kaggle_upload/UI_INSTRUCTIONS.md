# Web-UI upload + launch instructions — LOCAL PREPARATION ONLY

Prepared November 9, 2026 (ET). No upload, Kaggle run, API token, or real training update was made. Two fresh self-contained notebooks replace the stale code ZIP and the earlier blind-eight-hour recipe. This uses only the owned 319M weights/BPE. The raw owned base is already available independently at the existing JARVIS link.

## 1. Upload these TWO PRIVATE datasets

Use signed-in Kaggle **Create → New Dataset**. Select the named clean ZIP, not the entire staging directory. Folder snapshot artifacts are deliberately excluded from the verified ZIPs.

1. Dataset title **JARVIS Medium Resume**, slug **jarvis-medium-resume**, account `lanneryen`; **PRIVATE**.
   - Upload `/workspace/jarvis/kaggle_upload/jarvis-medium-resume_UPLOAD.zip` (~4.50 GB / 4.19 GiB).
   - The clean outer archive contains **step_14681.pt** (3.83 GB full resume), **best.pt** (671 MB historical weights), own tokenizer, config, fixed prompts, fair corpus, attribution and manifest. Do not expand the .pt files into their internal `data.pkl`/`data/` entries. A .pt is itself a Torch ZIP; only the outer upload ZIP is meant to be unpacked once.
   - Inspect the dataset file list and confirm both `.pt` filenames and tokenizer are present. Pick Other/appropriate owned-model labeling; preserve CC BY 4.0 notices for the small evaluation text.
   - NO duplicate train/val arrays: the existing `lanneryen/jarvis-data-medium` is required below.
2. Dataset title **JARVIS Human SFT**, slug **jarvis-human-sft**, account `lanneryen`; **PRIVATE**.
   - Upload `/workspace/jarvis/kaggle_upload/jarvis-human-sft_UPLOAD.zip` (exact size/hash in UPLOAD_MANIFEST.json).
   - Confirm train/val/test `_ids.npy` and `_mask.npy`, `examples.jsonl.gz`, SFT_MANIFEST.json and license notices.
   - Choose **Other/mixed**, NOT Apache-only/CC0. OASST Apache 2.0; Taskmaster CC BY 4.0; Dolly CC BY-SA 3.0; SQuAD CC BY-SA 4.0. Keep per-example attribution and all notices. This is not legal advice or clearance of derived weights.

All arrays, targets and checkpoints are hash-pinned. Existing `jarvis-data-medium` must contain train_tokens.npy SHA `38da3650ebd1e99b08ffcedff3acdf64b8b6e23b7a08c7e7f0b9c44f28c49d1c`, val_tokens.npy SHA `3a3925d9e38633fc487adef36a808a99084bacbcf63556b1a1d2a07f1a2597bb`. If mismatched/missing, STOP; do not silently train on another array.

## 2. Stage 1: continuation + cooldown (~3–4 hours maximum)

1. **Create → New Notebook → File → Import Notebook** (Upload Notebook in some Kaggle layouts). Import `/workspace/jarvis/kaggle_upload/jarvis_medium_continue.ipynb`. Suggested notebook slug **jarvis-medium-cooldown**; private.
2. Settings: **Python**, **GPU T4 x2**, **Internet OFF**, persistence/output saving enabled. This reference trainer uses **cuda:0 only**; it does not claim two-GPU scaling. Verify available account quota and session limit in Kaggle; neither was checked here. Standard Kaggle Torch, NumPy and tokenizers are required; missing packages fail closed, no pretrained downloads.
3. **Add Input**: `lanneryen/jarvis-medium-resume` and existing `lanneryen/jarvis-data-medium`. No stale `jarvis-kaggle-code` ZIP or pretrained dataset.
4. Leave **RUN_TRAINING=False** for an optional GPU preflight-only Run All. It must print PREFLIGHT PASSED, strict 292 Adam states, Adam step14679, model/global step14681, unchanged scaler and baseline near oldCE3.20954 / fairBPB1.66322. Failed checks stop before updates. CPU validation already passed, but CUDA/backward has not been tested here.
5. For the separately approved actual launch only, set **RUN_TRAINING=True**, **LOCAL_CPU_PREFLIGHT=False**. **Save Version → Save & Run All**. Do not just close an interactive session and assume outputs saved.
6. Budget **3.75h TOTAL**, including preflight, final eval and ten-minute finalization reserve. Up to **3000 extra counter steps / 49.15M token presentations**: stable loaded LR1.5e-4 for ~80% of time/steps, then cosine to 1.5e-6 (1% floor). Wall-time progress prevents a blind restart of the long original schedule. AMP skips remain distinguishable from counter steps. Early-stop logic only interrupts after near-complete cooldown; nonfinite/corrupt/degraded-fair checks stop earlier.
7. Wait for saved version to finish. In Output, inspect `/kaggle/working/jarvis_medium_output/{train_summary.json,metrics.jsonl,best.pt,latest.pt,best.json,latest.json,samples.txt,tokenizer.json,fair_corpus.jsonl,frozen_prompts.json}`. Only **best weights + latest full state** are retained. Atomic replacement requires temporary room; disk preflight requires >10GB and stops rather than silently skipping saves.
8. `train_summary.json` must say `stage=cpt_cooldown`, `status=complete`, contain `best_checkpoint_sha256`, `best_val_loss`, old validation/fair BPB and scheduler/last LR. Best remains step14500 if no new candidate beats it. Latest is the resume state, not necessarily best. Fixed samples are generated from latest and explicitly NOT training data.

**Resume is qualified, not exact replay.** Original step14681 contains model/Adam/scaler but lacks RNG/sampler/pending gradients/resolved args. We preserve actual Adam14679 and scaler; deliberately start a documented new sampler and cooldown policy. New latest saves RNG/sampler/schedule/args at optimizer boundaries. These notebooks are pinned to the original source; they are not a generic arbitrary-future-checkpoint resume tool.

**Expected quality:** there is no defensible numerical loss forecast from two old sessions. Acceptance target is a best oldCE lower than **3.206347** without worse fair BPB; it may remain flat or worsen. This closes the CURRENT compute-budget pretraining stage; it does not turn ~0.75 prior token-presentations/parameter into a fully trained general LM. Do not promise chat fluency from a few more hours.

## 3. Stage 2: human-target SFT (normally ~1–2.5h, cap 3.75h)

1. Import `/workspace/jarvis/kaggle_upload/jarvis_medium_human_sft.ipynb`; suggested slug **jarvis-medium-human-sft**, private.
2. Same Python / GPU T4 x2 / Internet OFF settings; one GPU actually used.
3. **Add Input → Notebook Outputs**: select exactly ONE successfully completed saved version of **jarvis-medium-cooldown**, including its `jarvis_medium_output` folder. Also attach `lanneryen/jarvis-human-sft` and existing `lanneryen/jarvis-data-medium` for unchanged legacy validation. No separate resume dataset is necessary here.
4. Optional default **RUN_TRAINING=False** preflight. It audits all **14,417 human targets** and shifted masks, source flags, data hashes, owned lineage, source best-weight hash, tokenizer and baseline score. It requires a real stage1 `status=complete`; the local CPU test's explicitly marked fixture cannot enable CUDA training.
5. For approved execution set **RUN_TRAINING=True**, **LOCAL_CPU_PREFLIGHT=False**, then **Save Version → Save & Run All**.
6. Fresh SFT AdamW is INTENTIONAL (LR3e-5, betas.9/.95, weight decay.01), not a failed CPT resume. Up to **two epochs** through **12,977 training examples**; ~13.29M padded input-token presentations and **788,874 assistant target tokens** maximum, ~812 effective32-example optimizer steps. Ends early for cap/patience/preservation gates; do not repeat to waste the full eight hours.
7. Format: `FACTS:
...
[HISTORY:
USER: ...
JARVIS: ...]
USER:
...
JARVIS:
`. Loss ONLY on exact human assistant target + EOS; facts, user/history and padding all masked. **2,971 train examples (22.9%)** use human extractive grounding. No manufactured refusal/persona/paraphrase targets. No actual JARVIS persona examples were supplied by a human, so **zero** invented persona targets were added.
8. Best selection requires improved assistant-dev CE while oldCE≤baseline+.25 and fairBPB≤baseline*1.05; severe regression stops. These are explicit heuristic regression gates, NOT factual-verification guarantees. If no SFT checkpoint clears them, best.pt stays the unchanged Stage-1 reference (`best_is_sft=false`). Do not claim SFT succeeded just because a notebook completed.
9. Inspect `/kaggle/working/jarvis_human_sft_output/{train_summary.json,metrics.jsonl,best.pt,latest.pt,samples.txt,...}`. Report old-val CE, 32-dialogue BPB, assistant dev/test CE and fixed prompts. Samples/test scores are from latest, not necessarily selected best; summary labels this. Compare both before any promotion. Preserve full latest separately for a future explicitly adapted resume.

## 4. Human data and quality caveats

- OASST: explicit human flags on target AND ancestors, no model_name, positive review, English; target rank0/unspecified, quality>=.5, human spam/PII/inappropriate labels0. No model moderation/classifier was used. Metadata cannot rule out unmarked pasted AI text; manually spot-review before launch.
- Taskmaster-1 written human self-dialogues only, not ASR transcripts. Action confirmations/transaction claims and obvious misleading capabilities filtered mechanically, not guaranteed perfectly removed.
- Grounded targets are unmodified human Dolly context-based answers and human SQuAD annotated spans, literal substrings of FACTS. No synthetic expansions. Source text may contain inaccuracies/bias; human authorship is not factual correctness. Unanswerables were skipped because no human refusal prose was provided.
- Whole tree/conversation/article/context splits and normalized long-input duplicate components; approximate semantic near-duplicate removal is NOT claimed. Existing32 WOz IDs reserved. The32 set is now a known comparison/regression set, NOT untouched final-test evidence.
- DailyDialog (noncommercial), PersonaChat (uncleared), all synthetic/model-written corpora, live/raw logs, generated samples and this report are excluded.
- Existing FineWeb-Edu/local pretraining mixture is reused by explicit brief; per-page rights/human authorship NOT independently audited. Upstream Edu filtering used a pretrained classifier; no new classifier or teacher is used by these notebooks.

## 5. After completion: review, NOT automatic live promotion

Read human dialogue/grounded samples and check copying/role confusion, answer support, memorization and safety. The base raw mode remains labeled experimental/unverified. J5 memory/verifier continues to own facts; SFT does not replace it. Any later serving-weight promotion needs explicit selection and the same 38 normal-mode regressions plus raw/guarded factual-leak tests. No pretrained weights, external LLM teacher/API, model-generated target, QPU or frozen FBSC change is part of this package.

Exact clean archive/notebook sizes and hashes: `UPLOAD_MANIFEST.json`. Non-updating CPU logs: `local_preflight_cooldown.log`, `sft_local_preflight.log`; mask/cooldown/tiny-metadata tests: `STATIC_AND_MASK_TESTS.json`. Actual GPU training/backward, CUDA saves, quota, and web upload remain untested/unperformed here.
