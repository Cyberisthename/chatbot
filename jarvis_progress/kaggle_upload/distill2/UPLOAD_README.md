# DISTILL-2: upload checklist (NOT uploaded, NOT launched)

Prereg PREREG.md frozen 2026-11-16 08:04:14 EST, sha256 b1020b626539eb8b4c0b281f1fecea95cff067578d07e74d164f2264d5710368.
Amendment 01 (code-only indentation fix found by the first CPU smoke) 08:06:58 EST, sha256 c8774f570a1af86a555764453f538835475cf575af8d919423a2ad13b568c302.

1. Notebook: create Kaggle notebook `lanneryen/jarvis-distill2` by importing `jarvis_distill2_LAUNCH.ipynb` (sha in SHA256SUMS.txt). Do not edit cells.
2. Attach existing inputs (no new dataset):
   - Notebook output of `lanneryen/jarvis-medium-human-sft3` (v1, run 369154977; adapter_best.pt 788cf98c…, sft800_base.pt 7b053921…)
   - Notebook output of `lanneryen/jarvis-distill1` (v1; student_D8_best.pt 0664f739…0ff7 = the init)
   - Dataset `lanneryen/jarvis-human-sft2`
   - Dataset `lanneryen/jarvis-human-sft`
   - Dataset `lanneryen/jarvis-data-medium` (legacy val only, reporting)
3. Accelerator GPU T4 x2 (teacher cuda:1, student cuda:0). Internet OFF. Save Version -> Save & Run All.
4. Expected ~3.0-3.1 h: preflight ~10-15 min, D8 train cap 2 h 45 min, final ~8 min. Hard wall 3.75 h.
5. Outputs: train_summary.json (E1-E4), metrics.jsonl, voice_generations.json (SFT-800, SFT3, D8), student_D8_best.pt.
6. After download: score with eval/score_voice11.py; if eligible, local staging under promotion gates 1-7 (staging ports only). No promotion without Lanner's review.
