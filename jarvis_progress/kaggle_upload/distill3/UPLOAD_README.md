# DISTILL-3: upload checklist (NOT uploaded, NOT launched)

Prereg PREREG.md frozen 2026-11-17 09:11:36 EST, sha256 ae45bff6f5045ba5bd4f1e9486d59625550ebb3dfd573f5504426d2b6c24f088.

1. Notebook: create Kaggle notebook `lanneryen/jarvis-distill3` by importing `jarvis_distill3_LAUNCH.ipynb` (sha in SHA256SUMS.txt). Do not edit cells.
2. Attach existing inputs (no new dataset):
   - Notebook output of `lanneryen/jarvis-medium-human-sft3` (v1, run 369154977; adapter_best.pt 788cf98c…, sft800_base.pt 7b053921…)
   - Notebook output of `lanneryen/jarvis-distill2` (v1; student_D8_best.pt f6f26a06…a332 = the init, step 7500)
   - Dataset `lanneryen/jarvis-human-sft2`
   - Dataset `lanneryen/jarvis-human-sft`
   - Dataset `lanneryen/jarvis-data-medium` (legacy val only, reporting)
3. Accelerator GPU T4 x2 (teacher cuda:1, student cuda:0). Internet OFF. Save Version -> Save & Run All.
4. Expected ~3.0-3.1 h: preflight ~10-15 min, D8 train cap 2 h 45 min, final ~8 min. Hard wall 3.75 h.
5. Outputs: train_summary.json (E1-E4), metrics.jsonl, voice_generations.json (SFT-800, SFT3, D8), student_D8_best.pt.
6. After download: score with eval/score_voice11.py; if eligible, local staging under promotion gates 1-7 (staging ports only). No promotion without Lanner's review.
