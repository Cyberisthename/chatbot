from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,math,statistics
O=Path('/workspace/jarvis/own_model_assess');r=json.loads((O/'results.json').read_text());p=json.loads((O/'provenance.json').read_text());raw=json.loads((O/'supplemental_raw_results.json').read_text());speeds=json.loads((O/'context_speed.json').read_text())
lines=[
'# JARVIS own-model assessment — step 1 only',
'',f"Completed {datetime.now(ZoneInfo('America/New_York')).strftime('%B %d, %Y, %I:%M %p')} ET (America/New_York).",
'', '## Bottom line',
'', '**We found and successfully ran the owned 319,121,408-parameter JARVIS checkpoint. It can produce short grammatical English, but it is not a usable conversational assistant or reliable factual paraphraser yet. Do not connect these weights to live chat now.**',
'', 'The 97.7M checkpoint is not on this box. Official Kaggle download stopped at a sign-in requirement, so no small-model samples, speed or new perplexity measurements were invented. Whether a third medium training session occurred remains unverified. The local folder `medium_v3` is consistent with notebook version 3 / the second training session, not proof of three sessions.',
'', '**No training, deployment, server/tunnel restart, QPU access, sending, pretrained-model download, or external-model generation occurred. JARVIS-5 on port 8099, ngrok, the disabled big library and JARVIS Core/FBSC were not modified.**',
'', '## 1. Exact artifacts and architecture',
'', '| Item | 97.7M base | 319.1M medium |',
'|---|---|---|',
'| Checkpoint | Not locally present; known Kaggle notebook `lanneryen/notebookbc86f823d0`, newest good `step_14863.pt` according to prior training records | `/workspace/jarvis/checkpoints/medium_v3/best.pt` |',
f"| Actual checkpoint file size | Not verifiable without download | **{r['bytes']:,} bytes ({r['bytes']/1024**2:.2f} MiB)** |",
'| Checkpoint step | `14863` reported newest good; best loss was around `14500`; not inspected | **14500** (inspected) |',
'| Parameters | Expected **97,700,352** from saved base preset; checkpoint not verified | **319,121,408** counted after strict load |',
'| Layers / width / heads | Expected 12 / 768 / 12 | Verified 24 / 1024 / 16 |',
'| FFN width / context | Expected 3072 / 512 | Verified 4096 / 512 |',
'| Attention | Saved notebook specifies plain causal attention; actual small checkpoint unverified | Plain causal multi-head attention, **not quantum attention or FBSC** |',
'| Tokenizer / vocab | Local own byte-level BPE, 16,000 tokens | Same exact byte-level BPE file, 16,000 tokens |',
'| Embeddings / activation | Expected learned positions, tied input/output embedding, pre-LayerNorm, GELU | Verified learned positions, tied input/output embedding, pre-LayerNorm, GELU |',
'| Last known loss | Last loss at `step_14863.pt` unknown; run reportedly crashed around step 15,700 from disk exhaustion | Final step 14,681: **3.2095414638519286** / PPL **24.7677** (saved training summary) |',
'| Best known loss | **3.135** / PPL **22.9886**, historical record only | **3.2063471913337707** / PPL **24.6887**, checkpoint metadata + summary |',
'', 'Architecture being “GPT-2-like” describes the network design, not use of GPT-2 pretrained weights. This assessment loaded only the custom owned JARVIS checkpoint using `torch.load(weights_only=True)` and strict state matching (0 missing, 0 unexpected keys). The visible trainer initializes its own network; this is not an audit that can prove the provenance of every historical training example.',
'', f"Medium checkpoint SHA-256: `{r['sha256']}`.",
'', '### Code, tokenizer and data paths',
'', '- Model: `/workspace/jarvis_kaggle/model/transformer.py` (5,935 bytes)',
'- Attention: `/workspace/jarvis_kaggle/model/attention.py` (6,100 bytes)',
'- Tokenizer wrapper: `/workspace/jarvis_kaggle/model/bpe_tokenizer.py` (2,959 bytes)',
'- Trainer: `/workspace/jarvis_kaggle/scripts/train.py` (19,042 bytes)',
'- Base notebook: `/workspace/jarvis_kaggle/notebook/jarvis_kaggle_train.ipynb` (6,756 bytes)',
'- Medium notebook: `/workspace/jarvis_kaggle/notebook/jarvis_kaggle_train_medium.ipynb` (5,685 bytes)',
'- Base tokenizer: `/workspace/jarvis_kaggle/bundle/tokenizer.json` (1,113,950 bytes)',
'- Medium tokenizer: `/workspace/jarvis_kaggle/bundle_medium/tokenizer.json` (1,113,950 bytes)',
f"- Identical tokenizer SHA-256: `{r['tokenizer_sha256']}`. Special IDs: pad 0, EOS 1, unknown 2.",
'- Medium summary: `/workspace/jarvis/checkpoints/medium_v3/train_summary.json` (1,327 bytes; see snapshot and provenance file for exact source stat).',
'- Code/tokenizer/summary snapshots are preserved under `source_snapshot/`; all original weights and source files remain in place.',
'', '### Training tokens: corpus size is not training exposure',
'', '| Bundle | Corpus training tokens | Validation tokens | Inputs |',
'|---|---:|---:|---|',
'| `bundle/` (base) | **22,071,297** | **1,161,217** | legacy chatbot/QA, literature/history/cyber passages, Gutenberg chunks, oversampled casual chat; optional notebook extra not verified |',
'| `bundle_medium/` | **195,999,745** | **3,999,745** | FineWeb-Edu sample-10BT **plus** local legacy/knowledge/chat mixture |',
'', 'The earlier phrase “196M FineWeb-Edu tokens” is imprecise: 196M is the **total mixed training corpus**. Saved metadata lists 342,368 FineWeb chunks and 70,998 local chunks; their token contributions are not separately established.',
'', 'Under the saved notebook recipe (effective batch 32 × 512 tokens), step 14,681 implies **240,533,504 token presentations** for medium (~1.23 passes over its 196M token count); small step 14,863 would imply **243,515,392 presentations** (~11 passes over its 22M token count). These are conditional arithmetic estimates, not audited counters: exact executed settings, restarts, sampler draws and AMP-skipped updates have not been recovered.',
'', '**Do not directly compare base 3.135 to medium 3.206 as proof that the smaller model is better. The local bundles and validation distributions differ. A fair comparison requires both weights on the same independent held-out text.**',
'', '### Third medium session?',
'', 'Recalled records say version 2 was the first run (~3.41 best); version 3 resumed at step 7,054 for a second eight-hour session and ended step 14,681 (~3.206 best). Local evidence contains only that version-3 best/summary. No evidence of a later third session was found, but current Kaggle state could not be inspected without authentication. Do not report “a third run never happened” as verified.',
'', '## 2. Fresh fixed-seed CPU samples',
'', 'Ten fixed prompts were saved before inference in `frozen_prompts.json`. Each ran at T=0.7 and T=1.0, top-k=40, up to 48 new tokens, seed 20261109 reset for every generation, EOS stopping, FP32, four CPU threads selected from a 1/2/4-thread microbenchmark. No repetition penalty, output cleanup, fact checker or J5 routing was used; these are direct model continuations. Token counts include generated EOS. Cross-hardware bit-for-bit identity is not guaranteed by seed alone.',
'', 'All 20 main completions and 6 supplementary raw-prompt completions are in **`samples.txt`**, with prompts, temperatures and timings. Raw prompts were also tested to distinguish a role-format problem from a more general lack of instruction/chat following.',
'', '### Representative outputs (continuations verbatim; not successful-answer cherry-picks)',
]
for sid in ['continuation_story','chat_hi','chat_followup','science','grounded_voice']:
 row=next(x for x in r['samples'] if x['id']==sid and x['temperature']==.7)
 lines += ['',f"**Prompt (T=0.7):** `{row['prompt'].replace(chr(10), ' / ')}`",'', '```text',row['output'],'```']
row=next(x for x in raw if x['prompt']=='how are you' and x['temperature']==1.0)
lines += ['', '**Raw prompt:** `how are you` (T=1.0)', '', '```text',row['output'],'```', '', 'This last completion continues the sentence “how are you ready…” rather than answering how JARVIS is doing. Changing the temperature does not turn a base text predictor into an assistant.',
'', '## 3. Measured CPU speed and memory',
'', '- Host: 8-core Intel Xeon CPU; CPU-only PyTorch 2.15.0. FP16 checkpoint loaded as FP32 for inference. No KV cache in the existing generator.',
f"- Model load + hash/preparation: **{r['load_seconds']:.2f}s**. Peak process RSS: **{r['max_rss_kib']/1024**2:.2f} GiB** (includes framework/checkpoint mappings, not only model tensors).",
f"- Main suite: **{r['total_generation_tokens']} generated tokens / {r['total_generation_seconds']:.2f}s = {r['overall_tokens_per_second']:.2f} tokens/sec**. Full 48-token completions took about **5.1–6.7 seconds** on these short prompts.",
'- Short 8-token microbenchmark: 1 thread 3.24 tokens/sec; 2 threads 6.91; 4 threads 12.12. Main outputs include longer/growing contexts, so 12.12 is not a realistic sustained-chat claim.',
'', '| Input history tokens | 16-token generation time | Sustained rate |', '|---:|---:|---:|']
for s in speeds:lines.append(f"| {s['input_tokens']} | {s['seconds']:.2f}s | {s['tokens_per_second']:.2f} tokens/sec |")
lines += ['', '**Feasibility:** short streamed replies could be practical after quality improves. At 384 input tokens, the current uncached generator needs nine seconds for just 16 new tokens; a 64-token reply would be roughly 36 seconds at that rate (an extrapolation, not a measured 64-token benchmark, and growing context may slow it further). CPU memory is not the main blocker. Long-context latency and, above all, bad dialogue relevance are. KV caching/BF16/int8 are future inference benchmarks on the same owned weights, not borrowed models and not quality fixes.',
'', '## 4. Small held-out-slice perplexity',
'', 'Fresh deterministic evaluation: first 2,048 target tokens in each existing validation file, 8 nonoverlapping 256-token target windows, batch 1, no optimization. This is a small noisy diagnostic, not the same estimator as the historical Kaggle loss.',
'', '| Model | Text slice | Mean NLL | PPL |', '|---|---|---:|---:|']
for x in r['perplexity']:lines.append(f"| 319.1M | `{x['path']}` (first 2,048 targets) | {x['mean_nll']:.6f} | {x['perplexity']:.4f} |")
lines += ['| 97.7M | unavailable weights | not measured | not measured |',
'', 'The same medium checkpoint scores very differently on the two text distributions. The 19.77 PPL is **not** a new improved checkpoint relative to its 24.69 historical PPL; the sampled text/context differ.',
'', '**Leakage caveat:** the existing prep splits are token-stream suffixes, not document-deduplicated heldouts; some chat was oversampled before splitting, and legacy `eval.jsonl` is among training inputs. Per-source and near-duplicate contamination are not audited. These figures do not establish broad world knowledge, reasoning, or robust chat ability.',
'', '## 5. Honest qualitative verdict',
'', '- **Fluency:** learned English clauses and a few coherent short continuations, but also malformed words, odd transitions and repetition. Not random initialization; not polished language quality.',
'- **Coherence:** often veers into unrelated website headings, movie/music lists, invented medical claims and repeated tokens. Short story continuation is substantially better than instruction response.',
'- **Chat ability:** greeting, “good you,” feelings, raw “how are you” and question-answer formats do not yield dependable conversational turns. This is primarily a base language model; a small amount of legacy casual-chat text does not make it properly role-conditioned or instruction-tuned.',
'- **Factual grounding:** explicit supplied oxygen text still yielded unsupported “Mind is a substance…” output. Supplying retrieved context alone is not an adequate verifier. Do not hand factual answers to this generator unchecked.',
'- **Speed:** usable for short output on CPU, poor as-is for long histories. Optimization cannot repair the missing conversational training.',
'- **What is not established:** we cannot yet assess the 97.7M weights or rank the two models fairly. No claim of matching ChatGPT or of a guaranteed number of training sessions is supportable.',
'', '## 6. Proposed next steps (not started)',
'', '1. **Finish assessment first:** parent facilitates official Kaggle sign-in; recover both small weights and the latest medium full-state checkpoint/summary; rerun the exact frozen suite and a shared independent heldout. Current CLI installation is ready at `kaggle_cli/bin/kaggle`; see `ACCESS_STATUS.md`. No tokens should be pasted into chat.',
'2. **Pretraining pilot:** propose one more 8-hour session of the owned 319M, with resumability and independent validation checks, then decide whether 1–3 more sessions are justified. Historical throughput implies ~125M token presentations per 8h. There is **no reliable predicted next loss**; ≤3.14 on the medium validation is a goal, not a forecast or a fair base-model comparison.',
'3. **Human-only chat SFT:** begin a 1–3M-token pilot from licensed human dialogue (Taskmaster, strictly nonsynthetic OASST1); optional DailyDialog is noncommercial/share-alike, and PersonaChat is not license-cleared yet. Persona training responses must be written by Lanner/humans unless synthetic-response generation is separately approved. Reserve a 4–8h GPU session for pilot plus evaluations; expand only if it works.',
'4. **Voice integration:** separate local worker, shadow mode first, no external model/API, J5 remains controller; checked facts/arithmetic remain deterministic until constrained factual phrasing proves safe. All old live checks, new sealed dialogues, actual serving-build checks and human review must pass before a separately authorized live change. Library stays off.',
'', 'Full compute assumptions, checkpoint risks, data filtering, no-distillation guardrails, evaluation gates and integration architecture: **`NEXT_STEPS.md`**. License/authorship evidence and legacy-data caveats: **`DATA_LICENSES_AND_PROVENANCE.md`**.',
'', '## Deliverables and limitations',
'', '- `REPORT.md` — this report.', '- `samples.txt` — all 26 direct continuations, including failures.', '- `results.json`, `supplemental_raw_results.json`, `context_speed.json` — raw measurements.', '- `frozen_prompts.json`, `supplemental_raw_prompts.json` — exact prompts/settings.', '- `assess.py`, `supplemental_raw.py`, `context_speed.py` and logs — reproducible assessment scripts; no training calls.', '- `checkpoint_inventory.json`, `provenance.json`, `source_snapshot/` — artifact inventory, hashes and source/tokenizer snapshots.', '- `NEXT_STEPS.md`, `DATA_LICENSES_AND_PROVENANCE.md`, `ACCESS_STATUS.md` — full plan, source review and access blocker.',
'', 'Assessment completeness: **medium measured; small blocked on official Kaggle authentication; third medium session unverified.** No refusal was bypassed, no credential files were read, and no session credentials were extracted or used for authentication. Public notebook fetches returning 404 were not treated as proof of deletion.',
]
# Correct the exact existing summary size from the source rather than relying on prose.
summary_path=Path('/workspace/jarvis/checkpoints/medium_v3/train_summary.json')
lines=[x.replace('(1,327 bytes; see snapshot and provenance file for exact source stat)',f'({summary_path.stat().st_size:,} bytes)') for x in lines]
(O/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('Wrote',O/'REPORT.md')
