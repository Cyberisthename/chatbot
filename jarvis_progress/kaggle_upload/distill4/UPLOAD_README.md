# DISTILL-4: upload checklist (NOT uploaded, NOT launched)

Prereg PREREG.md frozen 2026-11-18 07:46:03 EST, sha256 9547fadd455a4ff3dc4329223d88b281e5aa77fe91d05e4f49be39903100367d.

D12 layers [0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23], 168,015,872 params. CPU fp32 (this box, same worker9 path as DISTILL-1): 69.2-69.7 tok/s, 23-24 tokens in 0.40 s. Fits the 16-token grounded cap with margin; serve in fp32.

1. Notebook: create Kaggle notebook `lanneryen/jarvis-distill4` by importing `jarvis_distill4_LAUNCH.ipynb` (sha in SHA256SUMS.txt). Do not edit cells.
2. Attach existing inputs (no new dataset, no DISTILL-1/2/3 checkpoint):
   - Notebook output of `lanneryen/jarvis-medium-human-sft3` (v1, run 369154977; adapter_best.pt 788cf98c…, sft800_base.pt 7b053921…)
   - Dataset `lanneryen/jarvis-human-sft2`
   - Dataset `lanneryen/jarvis-human-sft`
   - Dataset `lanneryen/jarvis-data-medium` (legacy val only, reporting)
3. Accelerator GPU T4 x2 (teacher cuda:1, student cuda:0). Internet OFF. Save Version -> Save & Run All.
4. Expected ~3.0-3.2 h: preflight ~10-15 min, D12 train cap 2 h 45 min, final ~8-10 min. Hard wall 3.75 h.
5. Outputs: train_summary.json (E1-E4), metrics.jsonl, voice_generations.json (SFT-800, SFT3, D12), student_D12_best.pt.
6. After download: score with eval/score_voice11.py; if eligible, local staging under promotion gates 1-7 (staging ports only). No promotion without Lanner's review.
