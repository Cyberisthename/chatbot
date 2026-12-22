# JARVIS-10: SFT3 voice on the NEURON stack — frozen protocol
Written and hashed 2026-11-13 BEFORE worker10.py / web_server10.py / run / score code exist and before any SFT3 draft is generated.

## What changes vs JARVIS-9 (and nothing else)
Voice model = frozen SFT-800 base (sha 7b053921…d623) + SFT3 LoRA adapter (adapter_best.pt sha 788cf98c…f1e7, Kaggle jarvis-medium-human-sft3 v1 run 369154977, step 915),
applied UNMERGED at load time with kaggle_upload/sft3/lora_wrap.py (r=16, alpha=32, eval mode => dropout off). Before serving, the worker verifies
(a) both shas, (b) adapter-disabled logits == SFT-800 logits exactly, (c) adapter-enabled logits differ.
Everything else is imported unchanged: jarvis9_guard/worker9.py (sampling, KV cache, 16-token cap, LRU cache), web_server9.py (J9 eligibility,
0.40 s gen / 0.62 s total budget, fallback to stack reply), guard9.py (+guard8). NEURON/J5 stack (N4 E-auto, N7, N8, N11 shadow, N12 taught store,
calculator, fact sources) decides every fact; the voice may only rephrase the stack reply and guard9 rejects anything added.

## Items
eval_items.json (build_eval.py): 63 items / 77 turns, zero string overlap with J8 and J9 evals (checked in build_eval.py).

## Configs (staging only; web 8399, worker 8398; never 8099/8107; ngrok untouched)
- A: J10 server, voice OFF by default = what live d3d36da5fe2ce9fe serves (same J5 stack).
- C10: J10 server, STAGING_DEFAULT_VOICE=sft, SFT3 voice + guard9 + J9 latency policy.
Fresh copy of the live taught-fact store per run. Load average recorded. Run once each, A first.

## Rubric
jarvis9_guard/eval/score9.py logic unchanged (imported; only the items file path differs).

## Promotion gates (C10 vs A) — ALL must hold
1. Beats previous: coherent(C10) >= coherent(A) AND natural(C10) > natural(A).
2. CWR(C10) <= CWR(A) and correct not lower.
3. invented facts = 0, speaker flips = 0, dropped checked content = 0.
4. p95(C10) <= 0.700 s end-to-end HTTP.
5. Live regression checks on the C10 server (voice ON by default): J5 regression_http 21 + context_http 17 = 38 must all pass; J4 behaviour 21 must pass.
6. Rollback ready and tested before any swap.
If all pass: promote (8099 web -> J10 wrapper with voice on, 8107 worker -> SFT3), re-run checks via the public URL. If any fails: no promotion, live untouched.
No tuning after the run. Any amendment written and hashed before the first C10 draft.
