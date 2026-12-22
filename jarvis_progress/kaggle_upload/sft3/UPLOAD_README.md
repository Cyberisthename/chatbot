# SFT3: upload checklist (NOT uploaded, NOT launched)

Frozen prereg: PREREG.md written 2026-11-13 07:33:50 EST (America/New_York), sha256 c564dda072b281c15410a36915b67086ab5f5ed76191755b622a5ce258988bf3

1. Notebook: create Kaggle notebook `lanneryen/jarvis-medium-human-sft3` by importing
   `/workspace/jarvis/kaggle_upload/sft3/jarvis_medium_human_sft3_LAUNCH.ipynb`
   (sha256 in SHA256SUMS.txt). Do not edit cells after import.

2. Attach these existing inputs (no new training-data dataset):
   - Notebook output of `lanneryen/jarvis-medium-human-sft` (the completed v1 run). This is SFT-800; the script finds `best.pt` via `train_summary.json` with stage=human_sft, status=complete, best_checkpoint_sha256=7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623. Do NOT attach SFT2 output as the source.
   - Dataset `lanneryen/jarvis-human-sft2` (SFT2_MANIFEST.json sha256 9afc6b41176da813c63f2b64af35322a396dc5be6fd88fe7b09b9322c9d1780c)
   - Dataset `lanneryen/jarvis-human-sft` (round-1 replay + r1 eval)
   - Dataset `lanneryen/jarvis-data-medium` (legacy CPT val only)

3. Accelerator: GPU T4 x2. Internet OFF. Save & Run All.

4. Expected runtime: under 90 minutes. Hard cap 1.5 h total with a 12-minute reserve for final tests (training deadline ~78 min). SFT2 full-FT early-stopped in ~53 min; LoRA+KL adds a teacher forward so steps are slower, which is why the wall is tight and early-stop / the time cap may end the run before 2 epochs.

5. On-box SFT-800 (same bytes, not a Kaggle path): `/workspace/jarvis/checkpoints/medium_sft_800/best.pt`. Local CPU smoke test PASSED (SMOKE_TEST.log): 7,077,888 trainable LoRA params, base frozen, adapter-disabled logits equal SFT-800 exactly, KL works, adapter save/load matches, base unchanged after 3 CPU steps.

Package zip path is recorded at the bottom after the archive is hashed.

Promotion requires gates.passed in train_summary.json, frozen staging eval, live regression gates, and Lanner's review. LoRA stays unmerged. SFT-800 remains best unless all gates pass.

Package zip: /workspace/jarvis/kaggle_upload/jarvis-sft3_UPLOAD.zip (sha256 recorded in SHA256SUMS.txt after packaging).
