# Concrete next-stage plan — no Kaggle run or upload started

Updated November 9, 2026, America/New_York (ET). Browser downloads have resolved the missing-checkpoint assessment gap. The original plan remains in `NEXT_STEPS_INITIAL.md`; this file supersedes it.

## Decision from the fair comparison

Continue the **owned 319M model** as the stronger candidate for conversation training. On exactly the same 32 human Taskmaster dialogues, medium best scored 1.660587 bits/UTF-8-byte versus base's 3.961104; medium won all 32 documents. This is a human-dialogue language-prediction result, not evidence that either model can already converse or reason reliably. The base still reproduces its old validation loss (~3.13661), so the result is not explained by a broken base tokenizer.

## Resume readiness: qualified yes, NOT bit-exact

Full continuation checkpoint:
`/workspace/jarvis/checkpoints/medium_v3/step_14681/step_14681.pt`

- 3,829,819,659 bytes; SHA-256 `ac37e296cd69afb18dea58b9f2678f3bf9a110f598283d62bf02705fa21bf918`.
- FP32 model, all 292 AdamW parameter states, both moments, AMP scaler and global step 14,681 are present. Strict model load and AdamW state load passed; moment shapes match and all moments are finite. Scaler state could be loaded in a CPU-side structural test; actual CUDA continuation has not been tested in this assessment.
- Adam's internal step is 14,679, while the trainer's counter is 14,681. The two skipped optimizer updates are consistent with AMP overflow skips: do not “repair” the counters by editing them.
- No scheduler object, global RNG states, NumPy sampler bit-generator state, current gradient accumulation state, or resolved training arguments are saved. **An exact replay of the uninterrupted stochastic trajectory cannot be recovered from this checkpoint.** It does support a normal continuation preserving learned weights, Adam moments and scaler.
- The historical recipe used no finite `--steps` horizon, so its LR function is constant at **1.5e-4** after warmup. Reusing that recipe reconstructs the LR policy; absence of a scheduler object does not mean LR must restart at zero. The old sampler deliberately reseeds from `seed + start_step`, so resumed data order differs.
- `medium_v3/best.pt` (step 14,500, 671MB, FP16, best loss 3.2063471913) is weights-only. Keep it as the rollback/best checkpoint; do not confuse it with the full-state resume file.

## One proposed eight-hour continuation session

### What would be uploaded/attached — NOTHING uploaded yet

Attach the existing private `lanneryen/jarvis-data-medium` dataset; its local package is:
- `/workspace/jarvis_kaggle/jarvis-data-medium.zip` — 255,998,849 bytes; SHA-256 `80f19671230330552369ef9678e1d9cdff90638abf910280e69701f0abf66f4d`.
- It contains the original own 16k tokenizer and ~196M total training tokens, a FineWeb-Edu + local-text mixture. Do not silently swap tokenizers or feed the small bundle instead.

A proposed **private resume dataset**, not yet created, would contain:
1. `step_14681.pt` — the 3.83GB full-state checkpoint at the exact path above.
2. `best.pt` — `/workspace/jarvis/checkpoints/medium_v3/best.pt` (671,103,157 bytes; SHA-256 `d402d319ba7a33ee1d23f0fcd4e0293b0a139d8c111b872a97291845628e1cff`).
3. `best.json` with `{"step":14500,"eval_loss":3.2063471913337707}`.
4. `latest.txt` containing exactly `step_14681.pt` followed by a newline.
5. The verified tokenizer and its sidecar, model config, checkpoint hashes, training summary and attribution notices. Tokenizer SHA-256: `56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492`.

Attach an updated, reviewed `jarvis-kaggle-code` package. The existing local 17,123-byte archive is **not launch-ready without checking/rebuilding**: it is an older snapshot, while the current trainer has fail-open resume behavior that must be fixed before another run. The clean future package should contain only the own model/attention/tokenizer code, trainer, dependencies, continuation notebook and notices. Do not include pretrained weights, distillation scripts/data, credentials, institutional books or JARVIS Core/FBSC.

Creating/updating a private Kaggle dataset is still an external upload. Obtain the user's explicit approval before uploading or starting the session; this task only assessed files and wrote a plan.

### Required preflight/code preparation before any later launch

- Make required resume **fail closed**: absent/incompatible checkpoint or state load must abort, never print a warning and silently start from scratch. The present trainer has that unsafe fallback.
- Explicitly select the medium data path and verify tokenizer/data/checkpoint hashes, architecture, 292 optimizer states, global step 14,681, Adam step 14,679, LR 1.5e-4 and scaler before the first update. Do not pick the first arbitrary `train_tokens.npy` from all attached datasets.
- Copy resume artifacts from read-only Kaggle input to a single working checkpoint directory; point `latest.txt` there. Avoid duplicate `latest.pt` copies of the multi-GB full state.
- Save all future RNG states, sampler state, scheduler/resolved arguments, actual successful optimizer-update count, data/version hashes and best-validation metadata. Checkpoint at optimizer boundaries, or explicitly serialize pending accumulation/grads. This cannot restore missing past state but makes future continuation auditable.
- Pin/log source and environment versions; test CUDA state loading and one non-updating forward/validation pass on the selected T4. There was no CUDA/GPU test on this CPU box.
- Keep rolling newest two full checkpoints plus one best weights file; atomic saves, disk-space checks and best-loss metadata must survive continuation.

### Proposed runtime recipe

Use the successful historical architecture: own plain-attention 319,121,408 parameters; 24×1024, 16 heads, FFN 4096, context 512. AMP + gradient checkpointing; batch 2, accumulation 16; AdamW betas (0.9, 0.95), weight decay 0.1, LR 1.5e-4. Do not reset weights or optimizer.

The following is a **plan**, not an executed command, and assumes the fail-closed trainer preparation above:

```bash
python /kaggle/working/jarvis_kaggle/scripts/train.py \
  --data <verified-medium-dataset-directory> \
  --preset medium --attn plain \
  --batch-size 2 --grad-accum 16 --lr 1.5e-4 \
  --hours 8.0 --resume --grad-checkpoint \
  --ckpt-dir /kaggle/working/medium_continue \
  --ckpt-minutes 15 --keep-ckpts 2 \
  --log-every 50 --eval-every 500 --patience 6
```

Do **not** add `--steps 14681` (that is an absolute stopping step and would stop immediately), or a new total-step cosine horizon without deliberately designing and disclosing the changed schedule. Omitting `--steps` preserves the prior constant post-warmup LR recipe.

The notebook environment was T4×2, but this trainer is single-process/single-CUDA-device: two offered GPUs do not automatically double throughput. Budget **one eight-hour wall-time session**, plus setup/finalization, and check the account's actual quota/accounting and runtime limit before committing. No current quota is verified here.

### Expected throughput, loss and stopping

- Historical second session: 7,627 counter steps in 28,807 seconds. Expect roughly **7,500–7,700 additional counter steps**, ending around **22,200–22,400**, and **~123–126M token presentations** under the same recipe. AMP may skip a few actual updates.
- This repeats the existing 196M-token mixture; it is not 125M fresh facts. Add audited fresh text only in a separately specified experiment if the existing mixture saturates.
- **Expected loss, explicitly low confidence:** for budgeting, a best old-medium-validation CE around **3.10–3.20** is a rough heuristic expectation if improvement continues; this is NOT a fitted forecast or a confidence interval. It could plateau at the current 3.206 or worsen. No promised value is scientifically supported by two session summaries. Retain the existing 3.206 best if no new checkpoint beats it.
- Keep the legacy validation estimator unchanged for curve continuity. Also evaluate independent human-dialogue/prose dev text, and reserve a new sealed, document-disjoint final test. Do not train on the 32 conversations listed in `fair_corpus.jsonl`; exclude them and their near-duplicates from future SFT.
- “Beat small's old 3.135” is not a fair goal across different corpora. The current common-text test already favors medium strongly. Judge continuation on the **same** held-out texts and sampled coherence, not cross-corpus scalar loss.
- Early-stop after six 500-step evaluations without improvement (about three hours at historical speed), and abort on NaNs, corrupted saves, state mismatch or degraded held-out behavior. Eight hours is a budget, not permission to waste the full budget after a clear plateau.

## Human-only conversation SFT after that pretraining checkpoint decision

Use the owned model's weights; do not replace it with pretrained Llama/Qwen/GPT-2 weights or ask another LLM/API to generate responses.

1. **Taskmaster-1/2:** official data licensed **CC BY 4.0**; human workers wrote assistant turns, even where delivered by TTS. Preserve author attribution, source IDs and license; exclude the 32 common-evaluation IDs, reserve fresh full-conversation dev/test splits and remove unsupported action confirmations from JARVIS targets.
2. **OASST1:** **Apache 2.0**. Use only explicit `synthetic == false`, empty/null `model_name`, English, accepted/nondeleted/high-quality messages. Every retained ancestor and target must be human-authored; the collection contains synthetic records despite its general human-generated description. Keep notices and per-message provenance.
3. **DailyDialog:** **CC BY-NC-SA 4.0**. Exclude from the first broadly deployable mixture; only use in a separately tracked noncommercial/research experiment after resolving intended-use/share-alike obligations.
4. **PersonaChat:** human crowdworker dialogues, but the specific data license was not established in opened sources. Exclude until license/terms are verified; a software repository's license does not automatically license the dataset. Never let fictional persona biographies become claims about JARVIS.
5. **JARVIS persona set:** Lanner/humans author the target responses under the current no-distillation constraint. I have written behavior specifications, not a synthetic response-training corpus. Bot-written or other model outputs would require separate explicit approval; do not quietly include old `distill/` files.

Freeze source/version hashes, remove PII and duplicated/unknown-provenance text, split by entire conversation/tree before oversampling, and check all training records against evaluation IDs. No institutional-book redistribution.

Start with **1–3M curated dialogue tokens**, assistant-token-only cross entropy, EOS/role serialization, context 512, 1–3 epochs, tentatively LR 1e-5–3e-5 selected on dev. Keep recent complete turns; teach grounded copying/abstention through licensed human examples, not auto-generated factual assertions. Preserve clean/spicy control and facts/opinions/taught-belief separation in the controller.

At historical raw throughput, three passes over 1–3M tokens are ~0.2–0.6 hours of compute before setup, smaller-batch/packing inefficiency, validation and saving. Reserve **one 4–8h wall-time GPU session** for the pilot and evaluation, then measure. Human curation/writing can take longer than training. A later 5–10M-token scale-up is conditional, not approved or started.

## Integration remains later and gated

Keep J5, its memory, arithmetic, verification, library-OFF setting and rollback untouched. Use a separate owned-model worker in shadow mode first. Neither current model is ready to be the live voice, and medium failed even explicit factual copying in direct samples. Initially keep factual replies deterministic; use extractive/slot-constrained language if a later model phrases checked facts. A generic word-overlap verifier cannot prove semantic support for arbitrary generated text.

Benchmark KV caching and optionally BF16/int8 on these **same owned weights** later: current 384-token history slows medium to ~1.78 tokens/sec, versus base ~4.00. No optimization makes the current chat outputs trustworthy. Require blinded human conversation review, fresh factual/grounding tests, the existing 38 live checks and actual serving-build verification before a separately authorized deployment.
