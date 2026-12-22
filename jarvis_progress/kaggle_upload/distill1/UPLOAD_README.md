# DISTILL-1: upload checklist (NOT uploaded, NOT launched)

Prereg PREREG.md frozen 2026-11-13 10:45:49 EST, sha256 8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb.
Amendment 01 (selection = mean r2/r1 val CE; no r1 cap at save time; E2 still gates forgetting) 10:50:55 EST, sha256 168c656e9b67d0d24c471ea121380937eb0421a1b1e3f9c0be846f772093a643.
Fresh eval frozen 10:44:09 EST (eval/EVAL_FREEZE.sha256).

1. Notebook: create Kaggle notebook `lanneryen/jarvis-distill1` by importing `jarvis_distill1_LAUNCH.ipynb` (sha in SHA256SUMS.txt). Do not edit cells.
2. Attach existing inputs (NO new dataset needed; eval items are embedded and hash-checked):
   - Notebook output of `lanneryen/jarvis-medium-human-sft3` (completed v1, run 369154977; contains adapter_best.pt 788cf98c… and sft800_base.pt 7b053921…)
   - Dataset `lanneryen/jarvis-human-sft2`
   - Dataset `lanneryen/jarvis-human-sft`
   - Dataset `lanneryen/jarvis-data-medium` (legacy val only, reporting)
3. Accelerator GPU T4 x2 (teacher on cuda:1, student on cuda:0). Internet OFF. Save & Run All (Save Version -> Run All with outputs).
4. Expected runtime ~2.1-2.4 h: preflight ~15 min, D8 train cap 60 min + ~6 min final, D4 train cap 40 min + ~5 min final. Hard wall 3.0 h (D4 skipped if not enough time).
5. Outputs: train_summary.json (eligibility E1-E4 per student), metrics.jsonl, voice_generations.json (SFT-800, SFT3, D8, D4 on 80 voice items), student_D8_best.pt / student_D4_best.pt.
6. After download: score with eval/score_voice11.py, then stage eligible students locally (fp32 wrapper worker, staging ports only) under PREREG promotion gates 1-7. No promotion without Lanner's review.
Package zip: /workspace/jarvis/kaggle_upload/jarvis-distill1_UPLOAD.zip (its sha256 is in distill1/ZIP.sha256 on the box, written after zipping)
