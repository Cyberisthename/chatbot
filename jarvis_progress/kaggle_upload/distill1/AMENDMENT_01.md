# DISTILL-1 Amendment 01 (written before ANY Kaggle run / any trained student exists)

Prereg: PREREG.md sha 8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb (unchanged).

What was seen before this amendment: only the CPU smoke test (2 steps at ~1e-7 LR, 4 val rows): untrained depth-pruned init CE (D8 r2/r1 val 7.65/7.15, D4 10.63/11.30) vs SFT-800 4.02/3.29 on the same 4 rows. No trained-student metric exists.

Problem: the prereg's checkpoint-save rule required r1_val_ce <= SFT-800 r1_val_ce + 0.10 for every saved checkpoint. A smaller student starting near CE 7 may never clear that bar inside the time cap, so the run could save nothing and produce no artifact to evaluate, which conflates "no checkpoint" with "forgot round 1". Forgetting is already gated at the end by E2 (r1 TEST CE <= SFT-800 + 0.10).

Change (selection only; gates, data, recipe, caps, eval items unchanged):
1. Checkpoint selection metric = mean(r2_val_ce, r1_val_ce) on the same 256+256 val rows; a new best needs improvement > 1e-4. No r1 cap at save time. Init (step 0) is evaluated and saved as the starting best.
2. Eligibility E1-E4 and promotion gates 1-7 are exactly as in PREREG.md. E2 still enforces the round-1 anti-forgetting cap on the test split.
3. Local CPU smoke saves its 2-step checkpoint unconditionally to exercise save/reload/final-metric code; smoke artifacts are discarded and never staged.
