# DISTILL-1 preregistration: small fast JARVIS voice distilled from the SFT3 teacher

Frozen at: see PREREG_TIME.txt (written in the same command as PREREG.sha256, America/New_York). Do not edit after hashing.
Package: /workspace/jarvis/kaggle_upload/distill1/

## Why
SFT3 (SFT-800 319M + LoRA r16, adapter 788cf98c…f1e7) passed 38/38 regression and CWR-not-worse but failed promotion (p95 0.763 s > 0.700 s; 48/50 voice drafts cut off at the 0.40 s voice deadline, ~0.1 s/token on CPU). The NEURON stack stays in charge of facts; the voice only rephrases grounded stack replies. Goal: a smaller student of our own lineage that keeps SFT3's voice quality and fits >= 12-20 tokens in 0.40 s on this box.

## Measured CPU speed (random-init, before any training; bench_sizes.py, bench_results.json sha 44f81066…6764)
Exact worker9 KV-cache forward, 4 threads, interop 1, box load ~1, median of 3 after warm-up, 20 decode tokens, prompts of 40 and 100 tokens (J10 grounded voice prompts: p50 40, p95 102 input tokens).

| model | params | bf16-autocast (worker9 path) tok/s ; tokens in 0.40 s | fp32 (no autocast) tok/s ; tokens in 0.40 s |
|---|---|---|---|
| 319M d1024 L24 (reference) | 319,121,408 | 10.9-11.8 ; 3 | 29-33 ; 8 |
| **D8: d1024 L8** | 117,647,360 | 32-36 ; 11-13 | **87-98 ; 31-34** |
| D6: d1024 L6 | 92,463,104 | 32-35 ; 11-12 | 85-87 ; 30-31 |
| **D4: d1024 L4** | 67,278,848 | 47-65 ; 17-24 | **190-218 ; 72-82** |
| d768 L8 (scratch) | 69,361,152 | 56-57 ; 20-21 | 167-169 ; 62-64 |
| d512 L8 (scratch) | 33,657,856 | 148-158 ; 57-61 | 385-398 ; 149-155 |

Finding: on this CPU, bf16 autocast is ~3x SLOWER than fp32 (weights are re-cast every call). Students are therefore served in fp32 (no autocast) by a new wrapper worker (worker9 code imported unchanged except the autocast context); this is part of the candidate and is measured in the staging gates.

Chosen students (both depth-pruned from the SFT3 teacher, same width/tokenizer/vocab 16000, tied embeddings, plain attention, max_seq_len 512):
- **D8 (primary)**: 8 blocks copied from teacher layers [0,3,6,9,13,16,19,23]. 117,647,360 params. fp32: 31-34 tokens in 0.40 s (>= 20 with margin for the 16-token grounded cap).
- **D4 (fast fallback)**: 4 blocks from teacher layers [0,8,15,23]. 67,278,848 params. fp32: 72-82 tokens; bf16: 17-24.
Scratch-init students (d768/d512) are NOT trained: from-scratch init would need a pretraining corpus, and the only large token corpus on hand (jarvis-data-medium train tokens) mixes FineWeb with unverified non-human chatbot JSON, which breaks the human-written-only rule. Depth-pruned init from our own model keeps the from-scratch lineage (no pretrained open weights anywhere).

## Teacher and inputs (all hash-pinned; Internet OFF)
- Teacher = SFT3 = SFT-800 base (sft800_base.pt sha 7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623) + adapter_best.pt (sha 788cf98c15266958fbb8658a0e08a7aaade589814d8853d4a214688f8538f1e7, step 915), applied UNMERGED with the unchanged custom lora_wrap.py (r16, alpha 32, dropout off in eval). Frozen, eval mode, no_grad. Logits computed ON THE FLY on Kaggle (teacher on cuda:1 when two T4s exist). No precomputed logits, nothing heavy on this box.
- Kaggle inputs: notebook OUTPUT `lanneryen/jarvis-medium-human-sft3` (v1, run 369154977; located by train_summary.json stage=human_sft3, status=complete, best_adapter_sha256 = 788cf98c…); dataset `lanneryen/jarvis-human-sft2` (SFT2_MANIFEST sha 9afc6b41…780c); dataset `lanneryen/jarvis-human-sft` (SFT_MANIFEST sha b76a0779…b637); dataset `lanneryen/jarvis-data-medium` (val_tokens.npy sha 3a3925d9…97bb, legacy CPT val, reporting only).
- Tokenizer sha 56eb09d8…0492; fair corpus 6119550b…8e10; frozen prompts 851dd171…c34a.
- No new Kaggle dataset is needed. The fresh eval items (below) are embedded in the notebook config cell and hash-checked.

## Student init (locked)
Copy tok_emb, pos_emb, ln_f (lm_head tied to tok_emb) and the selected blocks from the teacher with the SFT3 LoRA delta merged INTO THE STUDENT COPY ONLY (W = W_base + 2.0 * B @ A, fp32). The teacher itself stays unmerged; the SFT3 artifact is not modified. Check: a 24-layer identity map must reproduce the unmerged teacher logits within 1e-3 (smoke test).

## Distillation recipe (the user's anti-forgetting method: KL to teacher + human CE + replay)
- All student weights trainable. Fresh AdamW, peak LR 2e-4, betas (0.9, 0.95), weight decay 0.01, grad clip 1.0, warmup 3% of planned steps then cosine to a 10% floor. fp16 autocast + GradScaler on CUDA. Seed 4242.
- Train mix: ALL round-2 human train examples (24,371) + ALL round-1 human train examples (12,977) as replay (the student is new, so it gets the full replay set rather than SFT3's 4,000). Human-written targets only (OASST1/2 Apache-2.0, Topical-Chat CDLA-Sharing-1.0, WoW / EmpatheticDialogues CC-BY-4.0, Taskmaster-1, Dolly-15k, SQuAD2 as in the pinned manifests). The same audits as SFT2/SFT3 (human_target, source/license, label == human answer).
- Micro-batch 8, accum 4 (effective 32), context 512, each micro-batch trimmed to its longest real row (trailing pad only; numerics unchanged).
- Loss per optimizer step, T = 1:
  `L = (CE_assist_sum + 1.0 * KL_assist_sum) / n_assist + 0.5 * KL_prompt_sum / n_prompt`
  where CE is on human assistant targets + EOS, KL = sum_v p_teacher * (log p_teacher - log p_student) (same kl_div form as SFT3), KL_assist on assistant target positions, KL_prompt on all other real (non-pad) next-token positions (prompt / FACTS / HISTORY text). Pad positions excluded.
- Epochs max 6. Eval every 250 optimizer steps and at the end. Selection metric: r2_val_ce (assistant CE, 256 val rows). New best needs improvement > 1e-4 AND r1_val_ce <= SFT-800 r1_val_ce (preflight) + 0.10. Early stop after 4 evals without a new best. Hard training caps: D8 60 min, D4 40 min. Run order: D8 then D4. If less than D4's cap + 15 min remains in the global wall, D4 is skipped and reported as skipped_time.
- Global wall HOURS = 3.0 including preflight and final tests. Fail closed on any hash/arch/count mismatch; never train on CPU.

## Offline metrics on Kaggle (per model: SFT-800, SFT3 teacher, D8, D4)
assistant CE on r2 val/test (test: all 1807) and r1 val/test (512), r2 test CE per category, grounded probe (same locked function as SFT2/SFT3, greedy, 200 held-out wow_grounded test rows, unsupported rate), old_val_ce and fair_bpb (reported only), greedy generations on the 80 voice items (max 32 new tokens, first line kept), and fp32/bf16 CPU-free param counts.

## Fresh held-out eval (frozen BEFORE this prereg; /workspace/jarvis/jarvis11_distill/eval/EVAL_FREEZE.sha256, 10:44:09 EST v2)
- voice_items.json sha 9e3d51d83e0a0b41b0337f666c1d077f2fd396d34b461aa5ef5404754b2677f9: 80 items = 25 grounded_rephrase, 15 social, **25 multi-step reasoning over FACTS**, **15 conversation (answer needs HISTORY)**. Scored by score_voice11.py (sha 0912bdfd…4532): gold accuracy, unsupported-content rate, empty rate; reasoning+conversation comparison vs SFT3 teacher with discordant counts and exact sign test.
- staging_items.json sha ca8506c5fa3e01a5638f6f5ed31857e3a7783ebd41886bab1de83973bf85857c: 38 items / 50 turns (casual, feelings, fact, unknown/abstain, multi-step math, teach -> distractor -> recall, multi-turn), J10 format, scored with jarvis9_guard/eval/score9.py logic unchanged.
- Zero string overlap with J8/J9/J10 evals and zero exact-question overlap with SFT train/val/test (build_report.json).

## Student eligibility for staging (on Kaggle outputs; all must hold)
E1 r2_test_ce(student) < SFT-800 r2_test_ce (preflight).
E2 r1_test_ce(student) <= SFT-800 r1_test_ce + 0.10 (round-1 not forgotten).
E3 grounded probe unsupported(student) <= SFT3 teacher probe unsupported (preflight) + 0.10.
E4 arch/param count exact, artifact save/load verified, all metrics finite.
Staging order: D8 first if eligible; D4 only if D8 is ineligible or D8 fails promotion gate 4 (latency). Each candidate's staging eval runs once.

## Promotion gates (local staging; web/worker on staging ports, never 8099/8107, ngrok 38539 and watchdog 38700 untouched; same as J10)
Configs: A = J11 server with voice OFF (= live d3d36da5fe2ce9fe behaviour); C11 = student voice (fp32 wrapper worker) + guard9 + J9 latency policy (0.40 s generation / 0.62 s total, fallback to stack reply). Fresh copy of the live taught-fact store per run, A first, run once each.
1. Beats live: coherent(C11) >= coherent(A) AND natural(C11) > natural(A).
2. CWR(C11) <= CWR(A) and correct not lower.
3. Invented facts = 0, speaker flips = 0, dropped checked content = 0.
4. p95(C11) <= 0.700 s end-to-end HTTP.
5. Live regression on the C11 server with voice ON: J5 regression_http 21 + context_http 17 = 38 pass; J4 behaviour 21 pass.
6. Rollback ready and tested before any swap.
7. Reported honestly, not a gate: student vs SFT3 teacher on the 40 reasoning+conversation voice items (and all voice categories).
Even if 1-6 pass, nothing goes live without Lanner's review (standing rule for SFT models). Rollback = keep current live build d3d36da5fe2ce9fe / 319M step 17681 worker.

## Not allowed
Changing layer maps, sizes, loss weights, LR, epochs, caps, data, eval items or gates after seeing any student metric; using eval items, probe rows, test splits or generations as training data; pretrained / HF / PEFT weights; external APIs; precomputing teacher logits on this box; touching live 8099/8107, ngrok, watchdog or JARVIS Core FBSC.

## Compute
Kaggle GPU T4 x2, Internet OFF, Save & Run All. Expected: preflight ~15 min (teacher + SFT-800 baselines, two probes), D8 <= 60 min train + ~8 min final, D4 <= 40 min + ~6 min; total ~2.2-2.6 h, hard wall 3.0 h.
