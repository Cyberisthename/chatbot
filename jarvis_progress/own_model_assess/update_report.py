from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,math
O=Path('/workspace/jarvis/own_model_assess');r=json.loads((O/'fair_comparison.json').read_text());old=json.loads((O/'results.json').read_text());check=json.loads((O/'downloaded_checkpoint_metadata.json').read_text());base=r['models']['base_14863'];best=r['models']['medium_best_14500'];latest=r['models']['medium_latest_14681'];v=json.loads((O/'base_validation_reproduction.json').read_text());manifest=r['corpus_manifest'];delta=r['comparisons'][0];reduction=100*(1-best['fair_score']['bits_per_byte']/base['fair_score']['bits_per_byte'])
L=['# JARVIS own-model assessment — both checkpoints recovered', '',f"Updated {datetime.now(ZoneInfo('America/New_York')).strftime('%B %d, %Y, %I:%M %p')} ET (America/New_York). This supersedes the missing-base assessment preserved in `REPORT_INITIAL.md`.",
'', '## Result in plain English',
'', f"**The owned 319M model is clearly better at predicting unseen modern human dialogue in this controlled comparison:** **{best['fair_score']['bits_per_byte']:.6f} bits/UTF-8-byte** versus the 97.7M model's **{base['fair_score']['bits_per_byte']:.6f}** (lower is better), a **{reduction:.1f}% reduction**, with medium winning all 32 conversations. Its latest full checkpoint is almost identical in quality. This does **not** make either model a usable chatbot yet; direct generations from both drift, invent facts or continue unrelated novels/web text.",
'', '**Resume:** medium can continue with its real FP32 weights, AdamW moments, AMP scaler and step counter. It **cannot resume the exact uninterrupted stochastic trajectory**, because RNG/sampler and accumulation states were not saved. The missing scheduler object is less serious here: the old recipe has a reconstructible constant post-warmup LR.',
'', '**No Kaggle run, upload, training update, live deployment, server/tunnel restart, external LLM call, pretrained-weight load or QPU action occurred. J5 on port 8099, ngrok, its library-OFF setting, and JARVIS Core/FBSC were not changed.**',
'', '## 1. Download verification and exact checkpoint paths',
'', 'Both browser downloads were already **native uncompressed PyTorch ZIP serialization archives**, not an outer ZIP containing a separate `.pt` file. `data.pkl`, tensor storages, byteorder and version entries were intact. There was no need to extract hundreds of tensor files and re-zip them.',
'', 'All entry CRCs were checked, SHA-256 hashes matched, and safe `torch.load(weights_only=True, mmap=True)` succeeded. Files were hard-linked into the requested directories, then the two original Download ZIP names were removed **after successful verification**. Their bytes are retained as loadable `.pt` checkpoints without duplicate expanded copies. No other Downloads or checkpoints were deleted.',
'', '| Model | Final usable path | Bytes | SHA-256 |', '|---|---|---:|---|']
for c in check:L.append(f"| {c['name']} | `{c['checkpoint']}` | {c['bytes']:,} | `{c['sha256']}` |")
L += ['| Medium best, retained | `/workspace/jarvis/checkpoints/medium_v3/best.pt` | 671,103,157 | `d402d319ba7a33ee1d23f0fcd4e0293b0a139d8c111b872a97291845628e1cff` |',
'', 'Confirmed absent after verification: `/home/box/Downloads/step_14863.zip` and `/home/box/Downloads/step_14681.zip`. A `.pt` is itself a ZIP-based format; changing the filename extension did not alter its contents. Requested `base_step_14863/` and `medium_v3/step_14681/` directories each contain a `.pt`, tokenizer/sidecar and extracted `model_config.json`.',
'', '### Verified architectures',
'', '| Feature | Base | Medium (best/latest) |', '|---|---|---|',
'| Parameters | **97,700,352** | **319,121,408** |',
'| Checkpoint steps | **14,863** | **14,500 best / 14,681 latest** |',
'| Layers / width / attention heads | **12 / 768 / 12** | **24 / 1024 / 16** |',
'| FFN / context | **3072 / 512** | **4096 / 512** |',
'| Attention | Plain causal multi-head | Plain causal multi-head |',
'| Other structure | Learned positions, pre-LayerNorm, GELU, tied token/output weights | Same |',
'| Checkpoint precision | FP32 full state | Best FP16 weights-only; latest FP32 full state |',
'| Vocab / tokenizer | Own 16,000-token byte-level BPE | Same exact BPE |',
'', '“GPT-2-like” describes architecture, not pretrained GPT-2 weights. Only the owned custom JARVIS checkpoints were loaded. None of the unrelated old pretrained/distillation artifacts on the box was used.',
'', '### Base tokenizer found and verified',
'', '- Original base tokenizer: `/workspace/jarvis_kaggle/bundle/tokenizer.json`.',
'- Original medium tokenizer: `/workspace/jarvis_kaggle/bundle_medium/tokenizer.json`.',
'- Both are 1,113,950 bytes, SHA-256 `56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492`. The tokenizer copies **inside both original training-data ZIPs also match**. IDs: pad 0, EOS 1, unknown 2.',
'- Verified copies/configs: `/workspace/jarvis/checkpoints/base_step_14863/{tokenizer.json,tokenizer.json.meta.json,model_config.json}` and `/workspace/jarvis/checkpoints/medium_v3/step_14681/{tokenizer.json,tokenizer.json.meta.json,model_config.json}`.',
f"- To rule out a wrong tokenizer as the cause of bad modern-dialogue results, the recovered base was reevaluated on its old validation with the trainer's seed-123, 20×batch-4×context-512 protocol: **loss {v['nll_per_token']:.6f}, PPL {v['perplexity']:.4f}**. That is close to the historically reported best **3.135** and supports the tokenizer/data association. The checkpoint itself does not embed a tokenizer hash; source bundle identity and reproduced loss provide the cross-check.",
'', 'Model/training code remains at `/workspace/jarvis_kaggle/model/{transformer.py,attention.py,bpe_tokenizer.py}` and `/workspace/jarvis_kaggle/scripts/train.py`; snapshots/hashes are under `source_snapshot/` and `provenance.json`.',
'', '## 2. Fair SAME-TEXT held-out comparison',
'', f"Frozen corpus: **{manifest['docs']} human-written Taskmaster-1 Wizard-of-Oz conversations, {manifest['tokens']:,} tokens and {manifest['utf8_bytes']:,} UTF-8 bytes**. CC BY 4.0. Source hash `{manifest['source_sha256']}`; corpus hash `{manifest['corpus_sha256']}`. Full source, selected IDs, raw text, selection rule and hashes are retained in `fair_eval_sources/`, `fair_corpus.jsonl`, and `fair_corpus_manifest.json`.",
'', 'Selection was fixed before scoring: SHA-256-sort conversation IDs with a fixed salt, take the first 32 qualifying dialogues, preserve complete raw human utterances separated by newline, up to 4096 characters. Text must round-trip exactly through BPE with zero unknown tokens. Four 32-token anchors per document were searched against the **complete base and medium training-token arrays**; no matching anchors were retained. This is a partial exact-overlap screen, not proof that no semantic/near-duplicate text exists anywhere in web pretraining. Taskmaster was later used by J5’s separate intent classifier, but these evaluations call the owned generative checkpoints directly, not J5 or that classifier.',
'', 'All checkpoints saw the **same raw text and same token IDs**. FP32 CPU, context up to 512, 256-target stride, EOS used only as document-start context, every text token scored exactly once, no end-EOS likelihood or padding counted. **BPB = total negative log likelihood / (ln(2) × original UTF-8 bytes)**. Because BPE is shared, per-token loss/PPL are also directly comparable. The domain is task-oriented human conversation; this is not a broad reasoning/factual benchmark.',
'', '| Checkpoint | Mean NLL/token ↓ | Perplexity ↓ | Bits/UTF-8-byte ↓ |', '|---|---:|---:|---:|']
for label,m in r['models'].items():
 s=m['fair_score'];L.append(f"| {label} | **{s['nll_per_token']:.6f}** | **{s['perplexity']:.4f}** | **{s['bits_per_byte']:.6f}** |")
lo,hi=delta['paired_document_bootstrap_95_interval']
L += ['', f"Paired document bootstrap (10,000 resamples, fixed seed): medium best minus base **{delta['bits_per_byte_delta']:.6f} BPB**, 95% interval **[{lo:.6f}, {hi:.6f}]**. Medium best and medium latest each had lower NLL on **32/32** documents. The uncertainty interval covers these sampled dialogues, not every language task.",
'', '**Interpretation:** medium is the better candidate for further conversation work on this evidence, even though base had the numerically lower historical loss on its own much narrower corpus. Cross-corpus 3.135 versus 3.206 was never a valid model ranking. Base is still a valid trained checkpoint: its reproduced legacy loss is low, but its novel human-dialogue generalization is very poor. Neither BPB nor perplexity is a percentage of correct answers or a chat-success rate.',
'', '## 3. Verbatim base samples and CPU speed',
'', 'The base ran the exact same ten prompts in `frozen_prompts.json`, T=0.7 and 1.0, seed 20261109 reset for every generation, top-k 40, up to 48 new tokens, EOS stopping, FP32, four threads, no KV cache, no J5 handlers, no reranker or answer cleanup. Six supplementary raw prompts use the same protocol as the earlier medium assessment. Every output, including failures, is in `base_samples.txt`; combined base+medium output is in `samples.txt`.',
]
# Representative complete, unedited generations, not snippets.
for sid in ['continuation_story','chat_hi','chat_followup','science']:
 s=next(x for x in base['samples'] if x['id']==sid and x['temperature']==.7)
 L += ['', f"**Prompt, T=0.7:** `{s['prompt'].replace(chr(10),' / ')}`", '', '```text',s['output'],'```']
s=next(x for x in base['raw_samples'] if x['prompt']=='how are you' and x['temperature']==1.0)
L += ['', '**Raw prompt, T=1.0:** `how are you`', '', '```text',s['output'],'```',
'', 'These are recognizable English/literary patterns, but they do not respond to the user’s intent. Raw prompts fail too, so this is not merely an unfortunate `User:`/`JARVIS:` role format. Neither model is presently suitable as the live voice; checked facts must remain with J5.',
'', '| CPU generation benchmark | Base 97.7M | Medium best 319M |', '|---|---:|---:|',
f"| Main 10×2 short-prompt suite | **{base['overall_tokens_per_second']:.2f} tokens/sec** | **{old['overall_tokens_per_second']:.2f} tokens/sec** (earlier same-protocol run) |",
'| 32 input tokens, 16 generated | 18.20 tokens/sec | 8.49 tokens/sec |',
'| 128 input tokens, 16 generated | 9.21 tokens/sec | 5.08 tokens/sec |',
'| 384 input tokens, 16 generated | 4.00 tokens/sec | 1.78 tokens/sec |',
'', 'Base generated 885 tokens in 39.89 seconds on the main suite; full 48-token replies took ~1.56–2.97 seconds. These are shared-box, CPU-only measurements, not isolated service latency guarantees. Base is faster but much worse on novel dialogue. Medium can fit in RAM, but its uncached generation becomes slow with history; optimization is a later task and would not repair content quality.',
'', '## 4. State recovery and exact-resume audit',
'', '| Saved / verified | Base 14,863 | Medium latest 14,681 | Medium best 14,500 |', '|---|---|---|---|',
'| Model strict load | Passed, 0 missing/unexpected | Passed, 0 missing/unexpected | Passed, 0 missing/unexpected |',
'| AdamW moments/state | **148 parameter states; load passed** | **292 parameter states; load passed** | Absent |',
'| Moment shapes / finite values | All matching / finite | All matching / finite | N/A |',
'| AMP scaler state | Present; structural load passed | Present; structural load passed | Absent |',
'| Trainer counter / Adam counter | 14,863 / 14,860 | 14,681 / 14,679 | 14,500 / absent |',
'| LR / betas / weight decay | 3e-4 / (0.9,0.95) / 0.1 | 1.5e-4 / (0.9,0.95) / 0.1 | Not resumable state |',
'| Scheduler object | Absent | Absent | Absent |',
'| Torch/CUDA/Python/NumPy RNG, sampler state | Absent | Absent | Absent |',
'| Pending gradients/accumulation + full args | Absent | Absent | Absent |',
'| Preserve optimizer/scaler continuation? | Yes, CPU structure validated | **Yes, CPU structure validated** | No, warm-start only |',
'| Bit-exact uninterrupted resume? | **No** | **No** | **No** |',
'', 'Internal Adam counters being slightly lower are consistent with AMP-skipped updates, not proof of corruption. There was no backward pass or optimizer update during verification. CPU structural loading is not a GPU execution test. The known constant post-warmup LR policy can be reconstructed from the recipe, but missing stochastic/sampler/accumulation state prevents an exact uninterrupted replay. Preserve the existing moments/counters rather than editing them.',
'', '### Training history and data size',
'', '- The provided browser version audit confirms **two substantive medium training sessions**: v1 failed after ~26 seconds; v2 and v3 each ran about eight hours. There was no completed third eight-hour session. `medium_v3` refers to notebook version 3. No new run was started here.',
'- Base corpus: **22,071,297 training tokens**, 1,161,217 validation tokens. Medium corpus: **195,999,745 total mixed training tokens**, 3,999,745 validation tokens. These counts are corpus size, not unique text guarantees or actual optimizer-update counters.',
'- Medium historical best old-validation loss: **3.2063471913** at step 14,500; final summary: **3.2095414639** at step 14,681. Base historical best: ~**3.135**; fresh recovered-step legacy validation: **3.136610**. These legacy losses are from different corpora and do not override the common-text result.',
'- Under saved recipes, roughly 243.5M token presentations at base step 14,863 and 240.5M at medium step 14,681 are conditional arithmetic estimates. AMP skips and unrecovered partial accumulation mean they are not exact counts of successful-update tokens.',
'- Legacy source provenance and suffix-based validation splits remain imperfect. Unknown/old synthetic materials, oversampled casual-chat duplicates, legacy eval-file ingestion, restricted books and unapproved distillation must be audited/excluded before new human-only chat SFT. See `DATA_LICENSES_AND_PROVENANCE.md`.',
'', '## 5. Concrete next step — plan only',
'', '**Recommend one eight-hour wall-time continuation of the owned 319M from the full step-14,681 checkpoint, then a human-only dialogue SFT pilot.** Do not use the weights-only best file to pretend optimizer state was resumed.',
'', '- Expected throughput under the historical recipe: ~7,500–7,700 counter steps / ~123–126M repeated token presentations; roughly step 22,300 by the end. Same architecture, AMP/checkpointing, batch 2, accumulation 16, LR 1.5e-4. The offered T4×2 environment does not make a single-device trainer use both GPUs.',
'- **Expected loss:** heuristic planning expectation **3.10–3.20** on the same old-medium validation if improvement continues, **low confidence, not a fitted forecast**. It could stall at 3.206 or worsen. Keep the current best if no improvement; stop after six failed 500-step evaluations. No promised chat-quality jump from more base text alone.',
'- Attach existing medium data; upload a new explicitly approved private resume dataset with full `step_14681.pt`, retained `best.pt`, `best.json`, `latest.txt`, tokenizer/config/hashes and notices. **No upload occurred.**',
'- Rebuild/review the code package before launch: old `/workspace/jarvis_kaggle/jarvis_kaggle_code.zip` differs from current model/trainer sources, and the current trainer silently starts fresh if resume fails. Required-resume failures must abort; save RNG/sampler/config state going forward. Detailed artifact paths, hashes, preflight requirements and a planned CLI command are in `NEXT_STEPS.md`.',
'- SFT initial sources: **Taskmaster CC BY 4.0** and rigorously human-only **OASST1 Apache 2.0** (`synthetic == false`, no model provenance throughout retained trees). DailyDialog is **CC BY-NC-SA 4.0**, so keep it out of the unrestricted initial mixture; PersonaChat remains excluded until its actual data license is verified. Preserve attribution/notices and reserve complete conversation/tree test splits.',
'- Persona target responses must be authored by Lanner/humans unless synthetic training text is separately approved. Do not use old Qwen/distillation scripts/files or have another LLM generate chat responses. First SFT pilot: 1–3M dialogue tokens, assistant-only loss, 1–3 epochs, small dev-tuned LR; reserve a 4–8h wall-time session including evaluation. No SFT corpus or training run was created.',
'- Later integration stays isolated/shadow-only first, with J5’s verified facts/math/memory in charge, library OFF and all live regressions plus human review before a separately authorized switch.',
'', '## Evidence files',
'', '- `fair_comparison.json` — per-document scores, all checkpoint metadata, resume load tests, bootstrap comparisons, base samples and CPU timings.',
'- `fair_corpus.jsonl`, `fair_corpus_manifest.json`, `fair_eval_sources/` — exact evaluation text/IDs/source hashes/CC BY notice. Exclude these IDs from all future SFT.',
'- `base_validation_reproduction.json` — tokenizer/archive hashes and historical-protocol sanity check.',
'- `downloaded_checkpoint_metadata.json`, `organize_checkpoints.log` — archive CRC/hash checks, state presence and verified original-ZIP cleanup.',
'- `base_samples.txt`, `medium_samples_initial.txt`, `samples.txt` — all direct generations, not selected successful examples.',
'- `fair_compare.py`, `prepare_fair_corpus.py`, `verify_base_validation.py`, `organize_checkpoints.py` and logs — reproducible read/evaluation/organization scripts; no training calls.',
'- `NEXT_STEPS.md`, `DATA_LICENSES_AND_PROVENANCE.md` — concrete continuation/SFT plan and source constraints.',
'- `REPORT_INITIAL.md`, `NEXT_STEPS_INITIAL.md` — preserved original assessment before browser downloads resolved access.',
]
(O/'REPORT.md').write_text('\n'.join(L)+'\n')
(O/'ACCESS_STATUS.md').write_text('''# Access status — updated after browser downloads\n\nThe parent supplied the user's downloaded checkpoints. Both are now verified, safely loadable local `.pt` files; no checkpoint access blocker remains for this assessment. The earlier official CLI attempt required authentication, but that does not stop the present local work. There is no need to ask the user for API tokens or restart sign-in to reproduce these local results.\n\nBase: `/workspace/jarvis/checkpoints/base_step_14863/step_14863.pt`.\nMedium full-state: `/workspace/jarvis/checkpoints/medium_v3/step_14681/step_14681.pt`.\nMedium best weights: `/workspace/jarvis/checkpoints/medium_v3/best.pt`.\n\nNative Torch ZIP entry CRCs, hashes and safe loads passed before the two original `/home/box/Downloads/step_*.zip` names were removed. No unrelated downloads were removed. See `downloaded_checkpoint_metadata.json`.\n\nThe supplied browser audit established v1 failed after 26 seconds, while v2 and v3 were the two substantive eight-hour medium sessions. No third completed eight-hour session occurred and no new run/upload was started here.\n''')
prov=json.loads((O/'provenance.json').read_text());prov['followup_downloaded_checkpoints']=check;prov['small_checkpoint_local']=True;prov['medium_third_training_session']='Parent browser audit: v1 failed 26s, v2 and v3 8h; two substantive sessions, no third completed 8h session.';prov['fair_corpus_manifest']=manifest;prov['base_tokenizer_validation_reproduction']=v;(O/'provenance.json').write_text(json.dumps(prov,indent=2))
print('Updated REPORT.md, ACCESS_STATUS.md, provenance.json. No training or external uploads.')
