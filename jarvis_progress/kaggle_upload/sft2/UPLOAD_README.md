# SFT round 2: upload checklist (NOT uploaded, NOT launched)
1. Kaggle dataset (private, license "Other / mixed"): lanneryen/jarvis-human-sft2
   Upload /workspace/jarvis/kaggle_upload/jarvis-human-sft2_UPLOAD.zip (52,730,848 B, sha256 1a0803f1deb61217371167d3a4e001593b692dc60991e3c9575c2dfd43700080)
   or the 20 files in jarvis-human-sft2/ (SFT2_MANIFEST.json sha256 9afc6b41176da813c63f2b64af35322a396dc5be6fd88fe7b09b9322c9d1780c, pinned in the notebook).
2. Notebook: lanneryen/jarvis-medium-human-sft2, imported from jarvis_medium_human_sft2_LAUNCH.ipynb (36,633 B, sha256 fd25e225…).
   Inputs: output of notebook lanneryen/jarvis-medium-human-sft (SFT-800 best.pt), lanneryen/jarvis-human-sft2, lanneryen/jarvis-human-sft, lanneryen/jarvis-data-medium.
   Accelerator GPU T4 x2; Internet OFF; Save & Run All.
3. Expected runtime: about 1,774 optimizer steps (28,371 examples / 32 per step × 2 epochs) × ~3.3 s ≈ 1.6 h, plus evals/tests/samples ≈ 2 h total. Hard cap 3.75 h. Early stop may end it sooner.
4. Local CPU preflight PASSED (PREFLIGHT_PASSED.log): SFT-800 reproduced (old_val_ce 3.2425 vs 3.2426 recorded).
Promotion requires the frozen staging eval, the live regression gates, and Lanner's review.
