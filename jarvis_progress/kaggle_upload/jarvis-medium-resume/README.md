# JARVIS medium owned-weight resume — PRIVATE

Upload ONLY the clean `jarvis-medium-resume_UPLOAD.zip`, not a recursive selection of this folder (it may contain system snapshot artifacts).

- `step_14681.pt`: original 3,829,819,659-byte FP32 model + all AdamW moments + AMP scaler. Optimizer-preserving continuation; old RNG/sampler/scheduler/pending gradients absent, so NOT bit-exact replay.
- `best.pt`: historical step14500 FP16 model-only reference; NOT a full resume.
- Own 16k byte BPE, config, fixed eval prompts and 32-dialogue held-out corpus, attribution and hashes.
- NO train/val arrays duplicated. Attach existing `lanneryen/jarvis-data-medium`. Exact token-array hashes are pinned by the notebook.
- Use fresh self-contained `jarvis_medium_continue.ipynb` (cooldown), then `jarvis_medium_human_sft.ipynb`. Do not attach stale code ZIPs.
- No pretrained weights, model/API teacher, generated targets, QPU, FBSC, credentials or runtime logs.
- Existing 196M training corpus (FineWeb-Edu + local text): inherited human authorship/per-page rights have NOT been audited. FineWeb-Edu's upstream filtering used a pretrained classifier; this is a provenance caveat, not newly generated dialogue. Training is an explicitly approved reuse, not a claim of a newly audited pure-human corpus.

The 32 evaluation conversations are human Taskmaster-1 WOz, CC BY 4.0; preserve the included official README and attribution. They are never SFT inputs. The corpus has already been used for model comparison, so it is a regression/dev set, not an untouched final test.
