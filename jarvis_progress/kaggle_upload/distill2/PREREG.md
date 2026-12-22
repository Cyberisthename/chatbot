# DISTILL-2 preregistration: D8 student, anti-forgetting continuation

Frozen at: see PREREG_TIME.txt (written in the same command as PREREG.sha256, America/New_York). Do not edit after hashing.
Package: /workspace/jarvis/kaggle_upload/distill2/ . Approved by Lanner ("sure ig", 2026-11-16) after the DISTILL-1 report.

## What is already known (disclosed; this design is informed by it)
DISTILL-1 (prereg 8ae6de9b…43cb, Amendment 01 168c656e…a643; Kaggle lanneryen/jarvis-distill1 v1, train_summary sha bd1a1f26…e57f, metrics.jsonl sha 7b14d427…3ae5):
- D8 (117,647,360 params, teacher layers [0,3,6,9,13,16,19,23]) stopped on its 60-min time cap at step 3642 (3 epochs), still improving every eval; best step 3500 (selection 2.8336). LR was still ~1e-4 at the stop: the cosine was planned over 6 epochs (~7000 steps) and never decayed.
- D8 final (test): r2_test 2.519 (SFT-800 3.117, SFT3 2.573) E1 PASS; r1_test 2.735 vs E2 limit 2.463+0.10 = 2.563 E2 FAIL; probe unsupported 0.095 (SFT3 0.22) E3 PASS; E4 PASS. old_val_ce 4.41 (SFT3 3.24), fair_bpb 1.589 (reporting only).
- D4 r1_test 3.026: dropped.
- Val trajectory D8 r1_val: 3.13 (step 250) -> 2.85 (1000) -> 2.71 (2000) -> 2.625 (3500), ~0.012 per 250 steps at the end.
- Data-only finding (no metrics involved): DISTILL-1 selected on the FIRST 256 rows of each val split. Round-1 val rows are ordered by source, so those 256 rows were 224 taskmaster1 / 17 squad2 / 13 oasst1 / 2 dolly, while the E2 test subset (first 512 of 743 test rows) is 391 taskmaster1 / 71 oasst1 / 41 squad2 / 9 dolly. Selection therefore barely saw the oasst1/squad2 kinds of round-1 data that E2 tests. Student r1 test-val gap was +0.11 vs teacher +0.02, consistent with this.

## Hypothesis
Continuing D8 with (a) a schedule that actually decays, (b) 50% round-1 replay, (c) heavier KL to the teacher on round-1 data, and (d) selection on the full val splits weighted toward round-1, brings r1_test_ce to <= 2.563 (E2) while keeping E1 and E3. Teacher r1_test is 2.473, so the student must get within ~0.09 of its teacher on round-1.

## Student init (locked): DISTILL-1 D8 best checkpoint
`student_D8_best.pt` sha256 0664f73986fbf8b6e6187740198de4ef5aee9feda75076be9f85381fda130ff7 (step 3500, stage distill1, layer map above, teacher shas SFT-800 7b053921…d623 + SFT3 adapter 788cf98c…f1e7, tokenizer 56eb09d8…0492, DISTILL-1 prereg sha), read from the notebook OUTPUT of `lanneryen/jarvis-distill1` v1. Fail closed if missing, duplicated, or any field differs; no silent fallback to the teacher copy.
Why this and not a fresh depth-pruned teacher copy: DISTILL-1 spent its whole hour climbing from CE ~6.6 (init) to 2.83 and was still improving with an undecayed LR; restarting from the teacher copy would spend ~1 h of the new cap re-reaching that point. The checkpoint is our own lineage (depth-pruned SFT3 copy trained only on the same pinned human data with KL to our own teacher), so no new data or weights enter. It was selected on val rows only; no test row has been trained on. Risk accepted: it already carries the round-1 drift, which this run must undo.

## Recipe (all locked)
- Teacher: unchanged SFT3 = SFT-800 + adapter step 915, unmerged, frozen, eval, no_grad, on cuda:1 (logits on the fly; nothing precomputed). Identity check (24-layer merged copy == unmerged teacher, <1e-3) kept.
- D8 only. All student weights trainable. Fresh AdamW, peak LR 1e-4, betas (0.9,0.95), wd 0.01, grad clip 1.0, fp16 autocast + GradScaler, seed 4343.
- Schedule: linear warmup 150 steps, then cosine over the WALL-CLOCK train cap (progress = elapsed / effective cap) to a 10% floor, so the LR fully decays whenever the cap hits.
- Batches: every optimizer step = 4 micro-batches of 8 rows (effective 32, ctx 512, trimmed to longest real row): 2 from round-1 train (12,977 rows), 2 from round-2 train (24,371 rows), separate shuffled pools, each reshuffled when exhausted. Round-1 share 50% (DISTILL-1: 34.7% natural mix). No epoch cap (time cap governs); epochs per pool reported.
- Loss per step, T = 1, per-source weights:
  `L = [sum_src W_CE[src]*CE_src + W_KLA[src]*KLA_src] / n_assist + [sum_src W_KLP[src]*KLP_src] / n_prompt`
  round-2: W_CE 1.0, W_KLA 1.0, W_KLP 0.5 (= DISTILL-1). round-1: W_CE 0.5, W_KLA 2.0, W_KLP 1.0. Rationale: round-1 rows are now repeated ~10x over the run, so hard-target CE on them is halved to limit memorisation and the teacher's soft targets (which already meet the round-1 bar: SFT3 r1_test 2.473) carry the signal. KL form identical to DISTILL-1 (sum_v p_t (log p_t - log p_s)), pad excluded.
- Eval every 500 optimizer steps and at the end on ALL val rows (r2 val 1860, r1 val 697). Selection = 0.3*r2_val_ce + 0.7*r1_val_ce (E1 has ~0.6 CE margin, E2 is the binding gate). Init (step 0) evaluated and saved as the starting best; a new best needs improvement > 1e-4. Early stop after 6 evals with no new best.
- Caps: D8 train cap 165 min (2 h 45 min), clipped to global wall minus a 15-min final reserve. Global wall HOURS = 3.75 including preflight and final tests (Kaggle limit 12 h). Never train on CPU.
- Data: unchanged hash-pinned `lanneryen/jarvis-human-sft2` (round 2) + `lanneryen/jarvis-human-sft` (round 1) only, same audits (human_target, source/license allow-list, labels == human answer for round 2; NEW: round-1 labels also checked == human answer for every row). Human-written, openly licensed only.
- Old-corpus replay: NOT used. The only old token corpus on hand (jarvis-data-medium train tokens) mixes FineWeb with unverified chatbot JSON, which breaks the human-written-only rule; the legacy val_tokens and fair corpus are evaluation sets. old_val_ce and fair_bpb stay reporting-only, exactly as in DISTILL-1.

## Offline metrics on Kaggle (SFT-800, SFT3 teacher, D8-init, D8-final)
Same as DISTILL-1: assistant CE r2 val/test (test first 4000 => all 1807) and r1 val/test (test first 512 of 743, unchanged E2 subset), r2 test per category, grounded probe (same function, 200 wow_grounded test rows), old_val_ce, fair_bpb, 80 voice generations. Val now uses all rows (affects reported val numbers and selection only, not gates). NEW reporting-only: r1 val and r1 test-512 CE per source. The D8-init numbers are its step-0 val metrics (full val); its test metrics are known from DISTILL-1.

## Eligibility for staging (unchanged E1-E4, against the in-run preflight references)
E1 r2_test_ce(D8) < SFT-800 r2_test_ce.
E2 r1_test_ce(D8) <= SFT-800 r1_test_ce + 0.10.
E3 probe unsupported(D8) <= SFT3 probe unsupported + 0.10.
E4 arch/param count exact (117,647,360), save/reload verified, all metrics finite.

## Promotion (unchanged from DISTILL-1 PREREG gates 1-7)
Local staging on staging ports only (never 8099/8107; ngrok 38539 and watchdog 38700 untouched), A = live behaviour (voice off) vs C11 = D8 fp32 voice + guard9 + J9 latency policy; gates: beats live (coherent >=, natural >), CWR not worse and correct not lower, invented facts / speaker flips / dropped checked content = 0, p95 <= 0.700 s HTTP, 38/38 live regression + J4 21/21, rollback tested. Frozen voice eval (voice_items sha 9e3d51d8…77f9) and staging items (ca8506c5…857c) unchanged; each staging eval runs once. Even if all pass, nothing goes live without Lanner's review. Rollback = current live build d3d36da5fe2ce9fe / 319M step 17681.

## Not allowed
Changing init, LR, schedule, loss weights, mix, selection, caps, data, eval items or gates after seeing any DISTILL-2 student metric; training on any val/test/probe/eval row; pretrained/HF/PEFT weights; external APIs; precomputing teacher logits on the box; touching live 8099/8107, ngrok, watchdog or JARVIS Core FBSC. A code-only bug fix found by the CPU smoke (before any Kaggle run) goes in a dated amendment that does not change the recipe.

## Compute and expected runtime
Kaggle GPU T4 x2, Internet OFF, Save & Run All. Preflight (audits + SFT-800/SFT3 full metrics) ~10-15 min, D8 train 165 min, final ~8 min: ~3.0-3.1 h total, hard wall 3.75 h. Expected ~8,000-9,500 optimizer steps (~10 round-1 passes, ~6 round-2 passes).

## Locked code
distill2_body.py is generated by make_body.py from the unchanged DISTILL-1 body by asserted string replacements; distill2_config.py holds every constant above. Hashes at freeze: distill2_body.py d678792608c7528af5adc277bcd06205a991ac1fa6303d569a773244bc96eb91, distill2_config.py 7ca6ee0f83f8e8e207e099fb7e6864225bb53ee9b763a8dc857d027101d20eec, make_body.py f7ba100f1dffbfe47574d6d98813d7688e458a3d2a164ca9bc5b7f803387c6b4, lora_wrap.py dc524e850eaf7dbd179555df21c726a89f524031dec460a97db6c899baebfa58 (unchanged from DISTILL-1).
