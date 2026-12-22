# DISTILL-3 preregistration: D8 student, freeze-lower-half continuation

Frozen at: see PREREG_TIME.txt (written in the same command as PREREG.sha256, America/New_York). Do not edit after hashing.
Package: /workspace/jarvis/kaggle_upload/distill3/ . Prepares a Kaggle upload only; not launched, not promoted.

## What is already known (disclosed; this design is informed by it)
DISTILL-1 (prereg 8ae6de9b…43cb, Amendment 01 168c656e…a643; Kaggle lanneryen/jarvis-distill1 v1, student_D8_best.pt sha 0664f73986fbf8b6e6187740198de4ef5aee9feda75076be9f85381fda130ff7, step 3500):
- D8 (117,647,360 params, teacher layers [0,3,6,9,13,16,19,23]) r2_test 2.519 E1 PASS; r1_test 2.735 vs E2 limit 2.563 E2 FAIL; probe unsupported 0.095 E3 PASS; E4 PASS.

DISTILL-2 (prereg b1020b626539eb8b4c0b281f1fecea95cff067578d07e74d164f2264d5710368, Amendment 01 c8774f57…c302, code-only indentation fix before any Kaggle run; Kaggle lanneryen/jarvis-distill2 v1; local copies of train_summary.json sha f7ae4f7d71cde3f73b6f7c4cb3fa56057a71c7a7cb68ca4a0973ca951b21a76f, metrics.jsonl sha 46accefa9e238cd083439fac43570407459c1dcd781c2cc8d023f4d6f1877e12):
- Continued D8 from the DISTILL-1 best, all weights trainable, peak LR 1e-4, 50/50 round-1/round-2 replay, round-1 KL heavier (W_CE 0.5 / W_KLA 2.0 / W_KLP 1.0), selection 0.3*r2_val + 0.7*r1_val on ALL val rows, wall-clock cosine, train cap 165 min.
- Ran 2 h 45 min to step 10048; best step 7500 (selection 2.5975). Final (best ckpt) test: r2_test 2.508 (E1 PASS vs SFT-800 3.117), r1_test 2.602 (E2 FAIL, limit 2.563, miss 0.039), unsupported 0.155 (E3 PASS vs SFT3 0.22 + 0.10 = 0.32), E4 PASS. Not staged or promoted.
- Val trajectory (full val): init r2 2.468 / r1 2.823; best step 7500 r2 2.466 / r1 2.654; then r1 plateaued (2.6538 at 7500, 2.6513 at 10000) while r2 worsened (2.466 -> 2.483). Teacher r1_test is 2.473, so the student is still 0.129 above its teacher and 0.039 above the E2 limit.
- Per-source r1_test512 at the DISTILL-2 best: taskmaster1 2.453 (already better than the teacher 2.518); the miss is concentrated on oasst1 (2.846 vs teacher 2.551) and some squad2 (1.003 vs 0.875). dolly is close (0.467 vs 0.410).
- At step 7500 the wall-clock cosine had already decayed the LR to ~2.4e-5 (progress ~0.75 of the 9900 s cap).

The DISTILL-2 best checkpoint itself is NOT on this box (only train_summary / metrics / voice outputs were downloaded). It must be attached as the notebook OUTPUT of `lanneryen/jarvis-distill2` v1; the file sha is pinned below. Fail closed if it is missing.

## Hypothesis
Continuing that same D8 checkpoint with (a) embeddings + the lower 4 of 8 student blocks hard-frozen, (b) the same 50/50 replay and round-1-heavy KL to the teacher, (c) a lower peak LR of 5e-5 on the unfrozen upper 4 blocks + ln_f only, and (d) the same r1-favoring selection, brings r1_test_ce to <= 2.563 (E2) while keeping E1 and E3.

## Freeze split (locked; justified from the data above, decided before this run)
Freeze: `tok_emb` (tied `lm_head` — same Parameter, required by the architecture and by E4), `pos_emb`, and student blocks 0,1,2,3. Train: student blocks 4,5,6,7 and `ln_f`. Exact unique-parameter counts: frozen 67,276,800, trainable 50,370,560, total still 117,647,360.

Why this cut, not another:
- The 8 student blocks map to teacher layers [0,3,6,9,13,16,19,23]. Blocks 0-3 are exactly the first half of the student and the early half of the teacher (layers 0-9 of 24). A clean half-split, chosen before any DISTILL-3 metric exists.
- DISTILL-2 trained all 117.6M weights and improved r1 through step 7500, then r1 flattened while r2 got worse. That is the signature of later capacity still moving after earlier features had settled. Freezing the lower half stops that unconstrained lower-layer drift and keeps the already-recovered round-1 features (taskmaster is already better than the teacher) in place.
- In this architecture, lower blocks + embeddings hold more stable lexical/syntactic features copied from the SFT3 teacher and already trained through DISTILL-1 and DISTILL-2. Upper blocks are the natural place left to close the remaining 0.039 CE, which lives mostly on oasst1-style open conversation, via KL to the teacher on round-1 data.
- Because `tok_emb` is tied to `lm_head`, freezing embeddings also freezes the output projection. That is accepted and recorded: the remaining gap has to be closed by blocks 4-7 + ln_f only. The saved artifact stays a plain tied 8-layer student; no architecture change.
- No LoRA on the frozen blocks. DISTILL-2 already used the KL + 50/50 replay half of the forgetting remedy with every weight free and almost made E2; the residual failure mode is late unconstrained drift, which a hard freeze directly stops. A LoRA on the frozen half would re-open a (low-rank) path for those layers to move and would complicate the E4 artifact (must stay exactly 117,647,360, tied, no adapter left in the file). The forgetting-remedy spirit is kept via KL to the teacher on round-1 data (W_KLA 2.0 / W_KLP 1.0) + 50/50 replay. Integrity checks (frozen weights byte-identical to the init, at every save and after reload) are part of the run.

## Student init (locked): DISTILL-2 D8 best checkpoint
`student_D8_best.pt` sha256 f6f26a06ac791e0eb9d60ac975add23640c83d3c097fc0363f7b02c4d364a332 (step 7500, stage distill2, layer map above, prereg sha b1020b62…0368, init_checkpoint_sha256 0664f739…0ff7 = the DISTILL-1 D8 best, teacher shas SFT-800 7b053921…d623 + SFT3 adapter 788cf98c…f1e7, tokenizer 56eb09d8…0492), read from the notebook OUTPUT of `lanneryen/jarvis-distill2` v1. Fail closed if missing, duplicated, or any field differs; no silent fallback to the DISTILL-1 checkpoint or to a teacher copy.
Why this and not a fresh student or the DISTILL-1 best: DISTILL-2 already spent 2 h 45 min walking r1_val from 2.823 to 2.654 and is 0.039 CE from E2. Restarting from DISTILL-1 would spend the new cap re-reaching that point. The checkpoint is our own lineage (depth-pruned SFT3 copy trained only on the same pinned human data with KL to our own teacher). It was selected on val rows only; no test row has been trained on. Risk accepted: it already carries the remaining r1 deficit, which this run must close without giving back E1/E3.

## Recipe (all locked)
- Teacher: unchanged SFT3 = SFT-800 + adapter step 915, unmerged, frozen, eval, no_grad, on cuda:1 (logits on the fly; nothing precomputed). Identity check (24-layer merged copy == unmerged teacher, <1e-3) kept.
- D8 only. Freeze as specified above; AdamW on the 50,370,560 trainable parameters only. Fresh AdamW, peak LR 5e-5 (half of DISTILL-2's 1e-4; at the DISTILL-2 best the cosine had already decayed to ~2.4e-5, so restarting at 1e-4 would jump LR ~4x on a nearly-converged student), betas (0.9,0.95), wd 0.01, grad clip 1.0 on trainable params only, fp16 autocast + GradScaler, seed 4444.
- Schedule: linear warmup 150 steps, then cosine over the WALL-CLOCK train cap (progress = elapsed / effective cap) to a 10% floor, so the LR fully decays whenever the cap hits.
- Batches: every optimizer step = 4 micro-batches of 8 rows (effective 32, ctx 512, trimmed to longest real row): 2 from round-1 train (12,977 rows), 2 from round-2 train (24,371 rows), separate shuffled pools, each reshuffled when exhausted. Round-1 share 50%. No epoch cap (time cap governs); epochs per pool reported.
- Loss per step, T = 1, per-source weights (unchanged from DISTILL-2):
  `L = [sum_src W_CE[src]*CE_src + W_KLA[src]*KLA_src] / n_assist + [sum_src W_KLP[src]*KLP_src] / n_prompt`
  round-2: W_CE 1.0, W_KLA 1.0, W_KLP 0.5. round-1: W_CE 0.5, W_KLA 2.0, W_KLP 1.0. KL form identical (sum_v p_t (log p_t - log p_s)), pad excluded.
- Eval every 500 optimizer steps and at the end on ALL val rows (r2 val 1860, r1 val 697). Selection = 0.3*r2_val_ce + 0.7*r1_val_ce (E1 has ~0.6 CE margin, E2 is the binding gate). Init (step 0) evaluated and saved as the starting best; a new best needs improvement > 1e-4. Early stop after 6 evals with no new best. Every save, and the reloaded best, must have frozen weights byte-identical to the init.
- Caps: D8 train cap 165 min (2 h 45 min), clipped to global wall minus a 15-min final reserve. Global wall HOURS = 3.75 including preflight and final tests (Kaggle limit 12 h). Never train on CPU.
- Data: unchanged hash-pinned `lanneryen/jarvis-human-sft2` (round 2) + `lanneryen/jarvis-human-sft` (round 1) only, same audits (human_target, source/license allow-list, labels == human answer for every round-1 and round-2 row). Human-written, openly licensed only.
- Old-corpus replay: NOT used, same reason as DISTILL-2 (jarvis-data-medium train tokens mix FineWeb with unverified chatbot JSON). old_val_ce and fair_bpb stay reporting-only.

## Offline metrics on Kaggle (SFT-800, SFT3 teacher, D8-init, D8-final)
Same as DISTILL-2: assistant CE r2 val/test (test first 4000 => all 1807) and r1 val/test (test first 512 of 743, unchanged E2 subset), r2 test per category, grounded probe (same function, 200 wow_grounded test rows), old_val_ce, fair_bpb, 80 voice generations. Val uses all rows (affects reported val numbers and selection only, not gates). Reporting-only: r1 val and r1 test-512 CE per source. The D8-init numbers are its step-0 val metrics (full val); its test metrics are known from DISTILL-2.

## Eligibility for staging (unchanged E1-E4, against the in-run preflight references)
E1 r2_test_ce(D8) < SFT-800 r2_test_ce.
E2 r1_test_ce(D8) <= SFT-800 r1_test_ce + 0.10.
E3 probe unsupported(D8) <= SFT3 probe unsupported + 0.10.
E4 arch/param count exact (117,647,360), tied lm_head, save/reload verified, frozen weights unchanged from init, all metrics finite.

## Promotion (unchanged from DISTILL-1 PREREG gates 1-7)
Local staging on staging ports only (never 8099/8107; ngrok 38539 and watchdog 38700 untouched), A = live behaviour (voice off) vs C11 = D8 fp32 voice + guard9 + J9 latency policy; gates: beats live (coherent >=, natural >), CWR not worse and correct not lower, invented facts / speaker flips / dropped checked content = 0, p95 <= 0.700 s HTTP, 38/38 live regression + J4 21/21, rollback tested. Frozen voice eval (voice_items sha 9e3d51d8…77f9) and staging items (ca8506c5…857c) unchanged; each staging eval runs once. Even if all pass, nothing goes live without Lanner's review. Rollback = current live build d3d36da5fe2ce9fe / 319M step 17681.

## Not allowed
Changing init, freeze split, LR, schedule, loss weights, mix, selection, caps, data, eval items or gates after seeing any DISTILL-3 student metric; training on any val/test/probe/eval row; pretrained/HF/PEFT weights; LoRA (or any adapter) on the student; external APIs; precomputing teacher logits on the box; touching live 8099/8107, ngrok, watchdog or JARVIS Core FBSC. A code-only bug fix found by the CPU smoke (before any Kaggle run) goes in a dated amendment that does not change the recipe.

## Compute and expected runtime
Kaggle GPU T4 x2, Internet OFF, Save & Run All. Preflight (audits + SFT-800/SFT3 full metrics) ~10-15 min, D8 train 165 min, final ~8 min: ~3.0-3.1 h total, hard wall 3.75 h. Expected a similar step count to DISTILL-2 (~8,000-10,000 optimizer steps) or slightly more if the frozen half makes the backward pass faster.

## Locked code
distill3_body.py is generated by make_body.py from the unchanged DISTILL-2 body (Amendment 01 hash 6906e3a0…cd4c) by asserted string replacements; distill3_config.py holds every constant above. Hashes at freeze: distill3_body.py cac565124cfad619f927755bb114e8e37f115df599ba733101ba3742e31e7225, distill3_config.py cf595b9e88fea24ddf7a5df812ceaf8a199ead714035dbd850cbc7c117f685d3, make_body.py b4e66e9b5a08f3891d92f6feb0f0a54d1f40bdcb63797e9b3f90b75de5720b9e, lora_wrap.py dc524e850eaf7dbd179555df21c726a89f524031dec460a97db6c899baebfa58 (unchanged from DISTILL-1/2).
