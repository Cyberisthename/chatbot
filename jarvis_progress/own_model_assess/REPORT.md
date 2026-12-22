# Latest approved execution update — November 09, 2026, 11:36 AM ET (America/New_York)

## RAW319M is live on the SAME link

https://borrowing-cackle-studio.ngrok-free.dev — **type `/raw`**, then send a normal message. **`/jarvis` or `/voice off` restores J5**. UI visibly explains the mode. Owned319M step14500 is pretrained from scratch but not chat-trained; no other model/API is behind it. Replies tagged `[raw 319M]` are intentionally unverified. 60-token cap, mechanical repetition/next-User cutoff, ~10s timeout; raw text is never taught or used for actions. Per-session context only.

Verbatim final live exchanges:

```text
User: hi
[raw 319M] hi
Java: hi
Java:
Latency: 1.748 s

User: how are you
[raw 319M] how are you
JOS: how are you
JOS: how can I be a user
Latency: 3.091 s

User: What is your name?
[raw 319M] how are you
JOS: how are you
JOS: how do
Latency: 2.96 s
```

Honest verdict: echoing, role confusion and incoherence; **not a usable chatbot yet**. `/voice own` is separately guarded <=40-token/4s nonfactual-only mode; all tested guarded candidates rejected and native J5 fallback returned. Facts/math/teaching never route to it. Do not credit the fallback's fluency to the319M.

Live wrapper `/workspace/jarvis/jarvis6_ownvoice`, build `1208a9a92d86bfe5`. Normal defaultOFF checks **38/38**, raw **8/8**, guarded factual/math passthrough passed, frozen67 files unchanged. Public ngrok OAuth302 unchanged; ngrok and watchdog never stopped. Final-check started 2026-11-09T11:34:00.032789-05:00 ET. Original swap0.383s; persistent taught-facts store preserved at `jarvis6_ownvoice/store/live_taught_facts.jsonl` (same hash at final check). BF16 CPU arithmetic, original owned-weight SHA verified; FP32 assessment below is separately labeled.

Rollback: `/workspace/jarvis/jarvis5_context/.venv/bin/python /workspace/jarvis/jarvis6_ownvoice/ops/rollback.py` (native J5 prewarm/check, preserve current store, swap8099, retire own worker; no tunnel changes).

## Revised Kaggle package READY; NOTHING uploaded/trained

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `/workspace/jarvis/kaggle_upload/jarvis-medium-resume_UPLOAD.zip` | 4,502,096,915 | `2fee611349ac0356a1aeb85055270c677c09b59662b5be5d4f8d2ce6a0831e4f` |
| `/workspace/jarvis/kaggle_upload/jarvis-human-sft_UPLOAD.zip` | 7,836,115 | `fea5ce9feeba075733a86d81069e9998e0e046502dd2ab107277d3b7d58d5e1c` |
| `/workspace/jarvis/kaggle_upload/jarvis_medium_continue.ipynb` | 33,296 | `21eb929ad76153d8847d826861813d90e2a6dfb43a155463e4f08db37ccd8334` |
| `/workspace/jarvis/kaggle_upload/jarvis_medium_human_sft.ipynb` | 35,448 | `1f6e4fb82569f41b3526ce7fcd4d8e17ef6a03a1b72b8f90f0d5631ba0f22ce7` |

Two PRIVATE datasets via signed-in UI: `lanneryen/jarvis-medium-resume` + `lanneryen/jarvis-human-sft`. ResumeZIP includes full3.83GB step14681 and671MB historical best; existing196M train/val arrays are reused, not uploaded twice. ZIPs explicitly exclude system snapshots; all members CRC/SHA verified. Use cleanZIPs, never the whole staging folders.

Stage1 <=3.75h total: optimizer/scaler-preserving CPT, up to3000 extra steps/49.15M token presentations, stable then cosine LR1.5e-4 toward1.5e-6, best+latest only, unchanged old val +32-dialogue BPB. Qualified resume, NOT missing-state bit-exact replay. Keep current3.206347best if no improvement; no promised loss forecast.

Stage2 <=3.75h (normally~1–2.5h): fresh low-LR AdamW human-only SFT, two epochs max; **12977 train /697 val /743 test**, **22.9% grounded train examples**. Only literal human target+EOS has loss. OASST explicit human target/ancestors (Apache2), written Taskmaster (CC BY4), exact grounded Dolly (CC BY-SA3) and SQuAD spans (CC BY-SA4). Mixed licenses/attributions included. **No invented persona/refusal targets; no human-authored persona lines supplied, so zero persona examples.** Metadata cannot guarantee no unmarked pasted AI text; human quality review is still needed. Existing FineWeb-Edu/local CPT corpus has un-audited per-page rights/human provenance and upstream classifier-filtering caveat. No generated samples/logs/reports are targets.

CPU no-update validations passed: Stage1 strict Adam/scaler/source oldCE **3.209558475**, BPB **1.663223181**; Stage2 original-best LOCAL FIXTURE audited all14417 targets/masks, oldCE **3.206337547**, BPB **1.660586501**, assistant-dev32 CE **3.588448077**. Compile, tiny masking-gradient/cooldown/safe-metadata tests pass. **No owned-model update; CUDA/backward/GPU saves remain untested.** Both notebooks default trainingFALSE; T4x2 selected but only cuda:0 used; InternetOFF. No Kaggle third session has run.

Exact upload/attach/SaveVersion steps: `/workspace/jarvis/kaggle_upload/UI_INSTRUCTIONS.md`. Revised decision/remaining gates: `NEXT_STEPS.md`. No auto-live SFT promotion. Prior process-inspection credential exposure is documented separately in `SECURITY_NOTE.md`; saved local log was redacted, no tunnel rotation/change attempted.

---

# Preserved checkpoint assessment and fair comparison

# JARVIS own-model assessment — both checkpoints recovered

Updated November 09, 2026, 10:48 AM ET (America/New_York). This supersedes the missing-base assessment preserved in `REPORT_INITIAL.md`.

## Result in plain English

**The owned 319M model is clearly better at predicting unseen modern human dialogue in this controlled comparison:** **1.660587 bits/UTF-8-byte** versus the 97.7M model's **3.961104** (lower is better), a **58.1% reduction**, with medium winning all 32 conversations. Its latest full checkpoint is almost identical in quality. This does **not** make either model a usable chatbot yet; direct generations from both drift, invent facts or continue unrelated novels/web text.

**Resume:** medium can continue with its real FP32 weights, AdamW moments, AMP scaler and step counter. It **cannot resume the exact uninterrupted stochastic trajectory**, because RNG/sampler and accumulation states were not saved. The missing scheduler object is less serious here: the old recipe has a reconstructible constant post-warmup LR.

Historical assessment-only scope (before the approved live wrapper): no training/upload/teacher/QPU occurred. **The subsequently approved live deployment is documented above; frozen J5/FBSC and ngrok remain unchanged.**

## 1. Download verification and exact checkpoint paths

Both browser downloads were already **native uncompressed PyTorch ZIP serialization archives**, not an outer ZIP containing a separate `.pt` file. `data.pkl`, tensor storages, byteorder and version entries were intact. There was no need to extract hundreds of tensor files and re-zip them.

All entry CRCs were checked, SHA-256 hashes matched, and safe `torch.load(weights_only=True, mmap=True)` succeeded. Files were hard-linked into the requested directories, then the two original Download ZIP names were removed **after successful verification**. Their bytes are retained as loadable `.pt` checkpoints without duplicate expanded copies. No other Downloads or checkpoints were deleted.

| Model | Final usable path | Bytes | SHA-256 |
|---|---|---:|---|
| base | `/workspace/jarvis/checkpoints/base_step_14863/step_14863.pt` | 1,172,585,057 | `a03da59f8a4bfcda2a21d62b483f8a53a78a9f81289a32167df337bf0b4363fb` |
| medium_latest | `/workspace/jarvis/checkpoints/medium_v3/step_14681/step_14681.pt` | 3,829,819,659 | `ac37e296cd69afb18dea58b9f2678f3bf9a110f598283d62bf02705fa21bf918` |
| Medium best, retained | `/workspace/jarvis/checkpoints/medium_v3/best.pt` | 671,103,157 | `d402d319ba7a33ee1d23f0fcd4e0293b0a139d8c111b872a97291845628e1cff` |

Confirmed absent after verification: `/home/box/Downloads/step_14863.zip` and `/home/box/Downloads/step_14681.zip`. A `.pt` is itself a ZIP-based format; changing the filename extension did not alter its contents. Requested `base_step_14863/` and `medium_v3/step_14681/` directories each contain a `.pt`, tokenizer/sidecar and extracted `model_config.json`.

### Verified architectures

| Feature | Base | Medium (best/latest) |
|---|---|---|
| Parameters | **97,700,352** | **319,121,408** |
| Checkpoint steps | **14,863** | **14,500 best / 14,681 latest** |
| Layers / width / attention heads | **12 / 768 / 12** | **24 / 1024 / 16** |
| FFN / context | **3072 / 512** | **4096 / 512** |
| Attention | Plain causal multi-head | Plain causal multi-head |
| Other structure | Learned positions, pre-LayerNorm, GELU, tied token/output weights | Same |
| Checkpoint precision | FP32 full state | Best FP16 weights-only; latest FP32 full state |
| Vocab / tokenizer | Own 16,000-token byte-level BPE | Same exact BPE |

“GPT-2-like” describes architecture, not pretrained GPT-2 weights. Only the owned custom JARVIS checkpoints were loaded. None of the unrelated old pretrained/distillation artifacts on the box was used.

### Base tokenizer found and verified

- Original base tokenizer: `/workspace/jarvis_kaggle/bundle/tokenizer.json`.
- Original medium tokenizer: `/workspace/jarvis_kaggle/bundle_medium/tokenizer.json`.
- Both are 1,113,950 bytes, SHA-256 `56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492`. The tokenizer copies **inside both original training-data ZIPs also match**. IDs: pad 0, EOS 1, unknown 2.
- Verified copies/configs: `/workspace/jarvis/checkpoints/base_step_14863/{tokenizer.json,tokenizer.json.meta.json,model_config.json}` and `/workspace/jarvis/checkpoints/medium_v3/step_14681/{tokenizer.json,tokenizer.json.meta.json,model_config.json}`.
- To rule out a wrong tokenizer as the cause of bad modern-dialogue results, the recovered base was reevaluated on its old validation with the trainer's seed-123, 20×batch-4×context-512 protocol: **loss 3.136610, PPL 23.0257**. That is close to the historically reported best **3.135** and supports the tokenizer/data association. The checkpoint itself does not embed a tokenizer hash; source bundle identity and reproduced loss provide the cross-check.

Model/training code remains at `/workspace/jarvis_kaggle/model/{transformer.py,attention.py,bpe_tokenizer.py}` and `/workspace/jarvis_kaggle/scripts/train.py`; snapshots/hashes are under `source_snapshot/` and `provenance.json`.

## 2. Fair SAME-TEXT held-out comparison

Frozen corpus: **32 human-written Taskmaster-1 Wizard-of-Oz conversations, 10,163 tokens and 30,680 UTF-8 bytes**. CC BY 4.0. Source hash `cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f`; corpus hash `6119550b3841e4272912f4a664a1545e5396e1eb659de38abf8d67e1cda78e10`. Full source, selected IDs, raw text, selection rule and hashes are retained in `fair_eval_sources/`, `fair_corpus.jsonl`, and `fair_corpus_manifest.json`.

Selection was fixed before scoring: SHA-256-sort conversation IDs with a fixed salt, take the first 32 qualifying dialogues, preserve complete raw human utterances separated by newline, up to 4096 characters. Text must round-trip exactly through BPE with zero unknown tokens. Four 32-token anchors per document were searched against the **complete base and medium training-token arrays**; no matching anchors were retained. This is a partial exact-overlap screen, not proof that no semantic/near-duplicate text exists anywhere in web pretraining. Taskmaster was later used by J5’s separate intent classifier, but these evaluations call the owned generative checkpoints directly, not J5 or that classifier.

All checkpoints saw the **same raw text and same token IDs**. FP32 CPU, context up to 512, 256-target stride, EOS used only as document-start context, every text token scored exactly once, no end-EOS likelihood or padding counted. **BPB = total negative log likelihood / (ln(2) × original UTF-8 bytes)**. Because BPE is shared, per-token loss/PPL are also directly comparable. The domain is task-oriented human conversation; this is not a broad reasoning/factual benchmark.

| Checkpoint | Mean NLL/token ↓ | Perplexity ↓ | Bits/UTF-8-byte ↓ |
|---|---:|---:|---:|
| base_14863 | **8.288485** | **3977.8015** | **3.961104** |
| medium_best_14500 | **3.474725** | **32.2889** | **1.660587** |
| medium_latest_14681 | **3.480242** | **32.4676** | **1.663223** |

Paired document bootstrap (10,000 resamples, fixed seed): medium best minus base **-2.300517 BPB**, 95% interval **[-2.355668, -2.242477]**. Medium best and medium latest each had lower NLL on **32/32** documents. The uncertainty interval covers these sampled dialogues, not every language task.

**Interpretation:** medium is the better candidate for further conversation work on this evidence, even though base had the numerically lower historical loss on its own much narrower corpus. Cross-corpus 3.135 versus 3.206 was never a valid model ranking. Base is still a valid trained checkpoint: its reproduced legacy loss is low, but its novel human-dialogue generalization is very poor. Neither BPB nor perplexity is a percentage of correct answers or a chat-success rate.

## 3. Verbatim base samples and CPU speed

The base ran the exact same ten prompts in `frozen_prompts.json`, T=0.7 and 1.0, seed 20261109 reset for every generation, top-k 40, up to 48 new tokens, EOS stopping, FP32, four threads, no KV cache, no J5 handlers, no reranker or answer cleanup. Six supplementary raw prompts use the same protocol as the earlier medium assessment. Every output, including failures, is in `base_samples.txt`; combined base+medium output is in `samples.txt`.

**Prompt, T=0.7:** `Once upon a time, a young student found a mysterious book.`

```text
 It was the letter on which it was addressed to a certain young lady, with a bright little square of lacqu snaffs, which she had just written in a rather hopeless manner, with a cross of the laucer. “
```

**Prompt, T=0.7:** `User: hi / JARVIS:`

```text
 Re-enterprint in Westhouse, 1894, with the head of the old
European edition. The new version of Novairi to the Academiepsean of Thibete,
and Sir
```

**Prompt, T=0.7:** `User: hi / JARVIS: Hey! How is your day going? / User: good you / JARVIS:`

```text
 your brown heart is up now; the yellow cold eye
Shooks all the clock, like the humorous ring-papers
and knaves. You are not ignorant of the state I am thus
corroborating
```

**Prompt, T=0.7:** `Question: What organ pumps blood around the human body? / Answer:`

```text
 Loose that the most just and possible thing; and after that
there’s no sense about any human being a sound of good, I began to experience
that there were fast, in some of them that a dear would sometimes be
```

**Raw prompt, T=1.0:** `how are you`

```text
, dear father? I see you are quite kind to me!”
```

These are recognizable English/literary patterns, but they do not respond to the user’s intent. Raw prompts fail too, so this is not merely an unfortunate `User:`/`JARVIS:` role format. Neither model is presently suitable as the live voice; checked facts must remain with J5.

| CPU generation benchmark | Base 97.7M | Medium best 319M |
|---|---:|---:|
| Main 10×2 short-prompt suite | **22.18 tokens/sec** | **8.24 tokens/sec** (earlier same-protocol run) |
| 32 input tokens, 16 generated | 18.20 tokens/sec | 8.49 tokens/sec |
| 128 input tokens, 16 generated | 9.21 tokens/sec | 5.08 tokens/sec |
| 384 input tokens, 16 generated | 4.00 tokens/sec | 1.78 tokens/sec |

Base generated 885 tokens in 39.89 seconds on the main suite; full 48-token replies took ~1.56–2.97 seconds. These are shared-box, CPU-only measurements, not isolated service latency guarantees. Base is faster but much worse on novel dialogue. Medium can fit in RAM, but its uncached generation becomes slow with history; optimization is a later task and would not repair content quality.

## 4. State recovery and exact-resume audit

| Saved / verified | Base 14,863 | Medium latest 14,681 | Medium best 14,500 |
|---|---|---|---|
| Model strict load | Passed, 0 missing/unexpected | Passed, 0 missing/unexpected | Passed, 0 missing/unexpected |
| AdamW moments/state | **148 parameter states; load passed** | **292 parameter states; load passed** | Absent |
| Moment shapes / finite values | All matching / finite | All matching / finite | N/A |
| AMP scaler state | Present; structural load passed | Present; structural load passed | Absent |
| Trainer counter / Adam counter | 14,863 / 14,860 | 14,681 / 14,679 | 14,500 / absent |
| LR / betas / weight decay | 3e-4 / (0.9,0.95) / 0.1 | 1.5e-4 / (0.9,0.95) / 0.1 | Not resumable state |
| Scheduler object | Absent | Absent | Absent |
| Torch/CUDA/Python/NumPy RNG, sampler state | Absent | Absent | Absent |
| Pending gradients/accumulation + full args | Absent | Absent | Absent |
| Preserve optimizer/scaler continuation? | Yes, CPU structure validated | **Yes, CPU structure validated** | No, warm-start only |
| Bit-exact uninterrupted resume? | **No** | **No** | **No** |

Internal Adam counters being slightly lower are consistent with AMP-skipped updates, not proof of corruption. There was no backward pass or optimizer update during verification. CPU structural loading is not a GPU execution test. The known constant post-warmup LR policy can be reconstructed from the recipe, but missing stochastic/sampler/accumulation state prevents an exact uninterrupted replay. Preserve the existing moments/counters rather than editing them.

### Training history and data size

- The provided browser version audit confirms **two substantive medium training sessions**: v1 failed after ~26 seconds; v2 and v3 each ran about eight hours. There was no completed third eight-hour session. `medium_v3` refers to notebook version 3. No new run was started here.
- Base corpus: **22,071,297 training tokens**, 1,161,217 validation tokens. Medium corpus: **195,999,745 total mixed training tokens**, 3,999,745 validation tokens. These counts are corpus size, not unique text guarantees or actual optimizer-update counters.
- Medium historical best old-validation loss: **3.2063471913** at step 14,500; final summary: **3.2095414639** at step 14,681. Base historical best: ~**3.135**; fresh recovered-step legacy validation: **3.136610**. These legacy losses are from different corpora and do not override the common-text result.
- Under saved recipes, roughly 243.5M token presentations at base step 14,863 and 240.5M at medium step 14,681 are conditional arithmetic estimates. AMP skips and unrecovered partial accumulation mean they are not exact counts of successful-update tokens.
- Legacy source provenance and suffix-based validation splits remain imperfect. Unknown/old synthetic materials, oversampled casual-chat duplicates, legacy eval-file ingestion, restricted books and unapproved distillation must be audited/excluded before new human-only chat SFT. See `DATA_LICENSES_AND_PROVENANCE.md`.

## 5. Concrete next step — plan only

**Recommend one eight-hour wall-time continuation of the owned 319M from the full step-14,681 checkpoint, then a human-only dialogue SFT pilot.** Do not use the weights-only best file to pretend optimizer state was resumed.

- Expected throughput under the historical recipe: ~7,500–7,700 counter steps / ~123–126M repeated token presentations; roughly step 22,300 by the end. Same architecture, AMP/checkpointing, batch 2, accumulation 16, LR 1.5e-4. The offered T4×2 environment does not make a single-device trainer use both GPUs.
- **Expected loss:** heuristic planning expectation **3.10–3.20** on the same old-medium validation if improvement continues, **low confidence, not a fitted forecast**. It could stall at 3.206 or worsen. Keep the current best if no improvement; stop after six failed 500-step evaluations. No promised chat-quality jump from more base text alone.
- Attach existing medium data; upload a new explicitly approved private resume dataset with full `step_14681.pt`, retained `best.pt`, `best.json`, `latest.txt`, tokenizer/config/hashes and notices. **No upload occurred.**
- Rebuild/review the code package before launch: old `/workspace/jarvis_kaggle/jarvis_kaggle_code.zip` differs from current model/trainer sources, and the current trainer silently starts fresh if resume fails. Required-resume failures must abort; save RNG/sampler/config state going forward. Detailed artifact paths, hashes, preflight requirements and a planned CLI command are in `NEXT_STEPS.md`.
- SFT initial sources: **Taskmaster CC BY 4.0** and rigorously human-only **OASST1 Apache 2.0** (`synthetic == false`, no model provenance throughout retained trees). DailyDialog is **CC BY-NC-SA 4.0**, so keep it out of the unrestricted initial mixture; PersonaChat remains excluded until its actual data license is verified. Preserve attribution/notices and reserve complete conversation/tree test splits.
- Persona target responses must be authored by Lanner/humans unless synthetic training text is separately approved. Do not use old Qwen/distillation scripts/files or have another LLM generate chat responses. First SFT pilot: 1–3M dialogue tokens, assistant-only loss, 1–3 epochs, small dev-tuned LR; reserve a 4–8h wall-time session including evaluation. No SFT corpus or training run was created.
- Later integration stays isolated/shadow-only first, with J5’s verified facts/math/memory in charge, library OFF and all live regressions plus human review before a separately authorized switch.

## Evidence files

- `fair_comparison.json` — per-document scores, all checkpoint metadata, resume load tests, bootstrap comparisons, base samples and CPU timings.
- `fair_corpus.jsonl`, `fair_corpus_manifest.json`, `fair_eval_sources/` — exact evaluation text/IDs/source hashes/CC BY notice. Exclude these IDs from all future SFT.
- `base_validation_reproduction.json` — tokenizer/archive hashes and historical-protocol sanity check.
- `downloaded_checkpoint_metadata.json`, `organize_checkpoints.log` — archive CRC/hash checks, state presence and verified original-ZIP cleanup.
- `base_samples.txt`, `medium_samples_initial.txt`, `samples.txt` — all direct generations, not selected successful examples.
- `fair_compare.py`, `prepare_fair_corpus.py`, `verify_base_validation.py`, `organize_checkpoints.py` and logs — reproducible read/evaluation/organization scripts; no training calls.
- `NEXT_STEPS.md`, `DATA_LICENSES_AND_PROVENANCE.md` — concrete continuation/SFT plan and source constraints.
- `REPORT_INITIAL.md`, `NEXT_STEPS_INITIAL.md` — preserved original assessment before browser downloads resolved access.
