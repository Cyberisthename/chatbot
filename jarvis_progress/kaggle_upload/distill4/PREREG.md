# DISTILL-4 preregistration: D12 student, fresh depth-pruned distillation from SFT3

Frozen at: see PREREG_TIME.txt (written in the same command as PREREG.sha256, America/New_York). Do not edit after hashing.
Package: /workspace/jarvis/kaggle_upload/distill4/ . Approved by Lanner ("yes", 2026-11-18) after the DISTILL-3 report. Prepares a Kaggle upload only; not launched, not promoted.

## What is already known (disclosed; this design is informed by it)
SFT3 (319M + LoRA) passed regression but failed promotion: p95 0.763 s > 0.700 s, because the voice was ~0.1 s/token on this CPU and 48/50 drafts hit the 0.40 s generation cap. The live HTTP gate is p95 <= 0.700 s; the voice policy is 0.40 s generation / 0.62 s total, served in fp32 (bf16 is ~3x slower on this CPU).

DISTILL-1 D8 (117,647,360 params, layers [0,3,6,9,13,16,19,23]) and D4 were the first depth-pruned students. Original box bench (bench_sizes.py, results sha 44f81066… in the DISTILL-1 package; exact worker9 KV-cache path, 4 threads, median of 3 after warm-up, 20 decode tokens, prompts of 40 and 100): D8 fp32 87-98 tok/s, 31-34 tokens in 0.40 s; D4 190-218 tok/s; 319M L24 29-33 tok/s, only 8 tokens in 0.40 s. D8 was chosen because 31-34 tokens in 0.40 s is >= 20 with margin for the 16-token grounded cap. DISTILL-1/2 D8 almost made E2 (r1_test 2.602 vs limit 2.563 after DISTILL-2) and passed E1/E3/E4, but was never promoted. DISTILL-3 (frozen lower half of that same D8) was prepared as a continuation; this run is a separate, wider student.

## Layer set (locked; chosen and justified before any DISTILL-4 training or smoke)
D12 keeps 12 of the 24 teacher layers: [0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23].
These are round(i * 23/11) for i = 0..11: even spacing across teacher layers 0-23, including both ends. Layer 0 (first block after embeddings) and layer 23 (last block before ln_f / tied lm_head) are kept, the same rule as D8 [0, 3, 6, 9, 13, 16, 19, 23] and D4 [0, 8, 15, 23]. The single mid-stack skip (10 then 13) is integer rounding of even spacing, analogous to D8's 9 then 13. Alternatives rejected before the run: every other layer starting at 0, [0,2,...,22], drops the last teacher layer; starting at 1 drops layer 0. Architecture is otherwise unchanged (d_model 1024, n_heads 16, d_ff 4096, vocab 16000, max_seq_len 512, plain attention, tied embeddings). Expected unique parameter count: 168,015,872.

## CPU speed (measured on this box BEFORE this prereg was frozen; not a training run)
Script distill4/bench_sizes.py sha b3f23407ec7b19a89dac497117f6c242cae148ec5409d26937c5c5b1175b8295, results bench_results.json sha ad1508c77fce1fac1ea7049c5ceb694cae4c01612f6002ee1d2896b98fa277e0, run 2026-11-18 07:43:40-07:44:02 EST. Same method as the DISTILL-1 bench (exact worker9 KV-cache forward, 4 threads, interop 1, random-init, median of 3 after 1 warm-up, 20 decode tokens, prompts 40 and 100). Load average ~0.72. Live JARVIS (worker 8107 / ngrok) was left running and was not touched.

| model | params | fp32 tok/s (L40 / L100) | tokens in 0.40 s | bf16 tok/s (L40 / L100) |
|---|---|---|---|---|
| D8 control (today) | 117,647,360 | 102.0 / 103.3 | 37 / 36 | 37.6 / 35.8 |
| **D12** | **168,015,872** | **69.2 / 69.7** | **24 / 23** | 26.7 / 26.0 |

The D8 control is a little faster than the original DISTILL-1 bench (87-98 tok/s, 31-34 tokens in 0.40 s). Even if D12 is scaled by that ratio (~59 tok/s, ~20 tokens in 0.40 s), it still meets the DISTILL-1 ">= 20 tokens in 0.40 s" margin for the 16-token grounded cap. On the measured numbers, 16-token fp32 generation is about 0.28-0.29 s (prefill 0.049-0.061 s + 16 * 0.0143-0.0145 s), inside the 0.40 s voice budget. Longer 32-token drafts can hit the 0.40 s cap (23-24 new tokens fit). Served in fp32, same as D8; bf16 is too slow. This is tighter than D8 but is not a clear miss of the p95 <= 0.700 s live budget: the 0.40 s generation cap can still finish a grounded reply, and the 0.62 s total policy leaves headroom for HTTP overhead. Staging p95 still has to be measured later, once, if the student is eligible. Decision: package.

## Hypothesis
A 12-layer depth-pruned copy of our SFT3 teacher, trained with the DISTILL-2 recipe (50/50 round-1 replay, round-1-heavy KL, wall-clock cosine, r1-favoring selection), gets closer to the teacher on round-1 than D8 did (more of the teacher's depth is kept) while still fitting the 0.40 s voice budget in fp32, and meets E1-E4.

## Student init (locked): fresh depth-pruned SFT3 teacher copy
Copy tok_emb, pos_emb, ln_f (lm_head tied to tok_emb) and teacher layers [0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23] from the teacher with the SFT3 LoRA delta merged INTO THE STUDENT COPY ONLY (W = W_base + 2.0 * B @ A, fp32). The teacher itself stays unmerged. Identity check: a 24-layer map must reproduce the unmerged teacher logits within 1e-3. All 168,015,872 student weights are trainable (this is not a DISTILL-3 freeze run). No DISTILL-1/2/3 checkpoint is used.

## Recipe (all locked; DISTILL-2 training recipe on a fresh student)
- Teacher: unchanged SFT3 = SFT-800 + adapter step 915, unmerged, frozen, eval, no_grad, on cuda:1 (logits on the fly; nothing precomputed). Identity check kept.
- D12 only. Fresh AdamW, peak LR 2e-4 (DISTILL-1's peak for a fresh depth-pruned init, whose step-0 CE was ~6.6; DISTILL-2's 1e-4 was explicitly for continuing an already-trained D8), betas (0.9,0.95), wd 0.01, grad clip 1.0, fp16 autocast + GradScaler, seed 4545.
- Schedule: linear warmup 150 steps, then cosine over the WALL-CLOCK train cap (progress = elapsed / effective cap) to a 10% floor.
- Batches: every optimizer step = 4 micro-batches of 8 rows (effective 32, ctx 512, trimmed to longest real row): 2 from round-1 train (12,977 rows), 2 from round-2 train (24,371 rows), separate shuffled pools, each reshuffled when exhausted. Round-1 share 50%. No epoch cap (time cap governs); epochs per pool reported.
- Loss per step, T = 1, per-source weights (unchanged from DISTILL-2):
  `L = [sum_src W_CE[src]*CE_src + W_KLA[src]*KLA_src] / n_assist + [sum_src W_KLP[src]*KLP_src] / n_prompt`
  round-2: W_CE 1.0, W_KLA 1.0, W_KLP 0.5. round-1: W_CE 0.5, W_KLA 2.0, W_KLP 1.0. KL form identical (sum_v p_t (log p_t - log p_s)), pad excluded.
- Eval every 500 optimizer steps and at the end on ALL val rows (r2 val 1860, r1 val 697). Selection = 0.3*r2_val_ce + 0.7*r1_val_ce. Init (step 0) evaluated and saved as the starting best; a new best needs improvement > 1e-4. Early stop after 6 evals with no new best.
- Caps: D12 train cap 165 min (2 h 45 min), clipped to global wall minus a 15-min final reserve. Global wall HOURS = 3.75 including preflight and final tests (Kaggle limit 12 h). Never train on CPU. A D12 step will be slower than a D8 step; the time cap governs, and the step count is reported.
- Data: unchanged hash-pinned `lanneryen/jarvis-human-sft2` (round 2) + `lanneryen/jarvis-human-sft` (round 1) only, same audits (human_target, source/license allow-list, labels == human answer for every round-1 and round-2 row). Human-written, openly licensed only.
- Old-corpus replay: NOT used, same reason as DISTILL-2. old_val_ce and fair_bpb stay reporting-only.

## Offline metrics on Kaggle (SFT-800, SFT3 teacher, D12-init, D12-final)
Same as DISTILL-2: assistant CE r2 val/test (test first 4000 => all 1807) and r1 val/test (test first 512 of 743, unchanged E2 subset), r2 test per category, grounded probe (same function, 200 wow_grounded test rows), old_val_ce, fair_bpb, 80 voice generations. Val uses all rows (affects reported val numbers and selection only, not gates). Reporting-only: r1 val and r1 test-512 CE per source. The D12-init numbers are its step-0 val metrics (full val) plus, at the end, the same test metrics as every other model.

## Eligibility for staging (unchanged E1-E4, against the in-run preflight references)
E1 r2_test_ce(D12) < SFT-800 r2_test_ce.
E2 r1_test_ce(D12) <= SFT-800 r1_test_ce + 0.10.
E3 probe unsupported(D12) <= SFT3 probe unsupported + 0.10.
E4 arch/param count exact (168,015,872), 12 layers, tied lm_head, save/reload verified, all metrics finite.

## Promotion (unchanged from DISTILL-1 PREREG gates 1-7)
Local staging on staging ports only (never 8099/8107; ngrok 38539 and watchdog 38700 untouched), A = live behaviour (voice off) vs C11 = D12 fp32 voice + guard9 + J9 latency policy; gates: beats live (coherent >=, natural >), CWR not worse and correct not lower, invented facts / speaker flips / dropped checked content = 0, p95 <= 0.700 s HTTP, 38/38 live regression + J4 21/21, rollback tested. Frozen voice eval (voice_items sha 9e3d51d8…77f9) and staging items (ca8506c5…857c) unchanged; each staging eval runs once. Even if all pass, nothing goes live without Lanner's review. Rollback = current live build d3d36da5fe2ce9fe / 319M step 17681.

## Not allowed
Changing the layer map, size, init, LR, schedule, loss weights, mix, selection, caps, data, eval items or gates after seeing any DISTILL-4 student metric; training on any val/test/probe/eval row; pretrained/HF/PEFT weights; external APIs; precomputing teacher logits on the box; touching live 8099/8107, ngrok, watchdog or JARVIS Core FBSC. A code-only bug fix found by the CPU smoke (before any Kaggle run) goes in a dated amendment that does not change the recipe.

## Compute and expected runtime
Kaggle GPU T4 x2, Internet OFF, Save & Run All. Preflight ~10-15 min, D12 train 165 min, final ~8-10 min: ~3.0-3.2 h total, hard wall 3.75 h. Step count will be lower than DISTILL-2's ~10,048 because the student is 12 layers instead of 8.

## Locked code
distill4_body.py is generated by make_body.py from the unchanged DISTILL-2 body (Amendment 01 hash 6906e3a0…cd4c) by asserted string replacements; distill4_config.py holds every constant above. Hashes at freeze: distill4_body.py 5121c5ba5871458387436ccaa058ad728c9732140d93bbb677838453d10ec538, distill4_config.py 45f5e6d88f1c2910492c06a18177dea71b4aa98b731c68053a1ee56a21dcf1df, make_body.py 39626b15656a4d9b2a91a7587d88303869f031b85be4f5aa9a5525c3c0a8e389, lora_wrap.py dc524e850eaf7dbd179555df21c726a89f524031dec460a97db6c899baebfa58 (unchanged from DISTILL-1/2/3), bench_sizes.py b3f23407ec7b19a89dac497117f6c242cae148ec5409d26937c5c5b1175b8295, bench_results.json ad1508c77fce1fac1ea7049c5ceb694cae4c01612f6002ee1d2896b98fa277e0.
