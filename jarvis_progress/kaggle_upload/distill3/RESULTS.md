# DISTILL-3 results (prereg sha ae45bff6…, Kaggle lanneryen/jarvis-distill3 v1)
Status: complete, early_stop at step 3000 (2666 s), best_step 0 (= DISTILL-2 init; no checkpoint beat it). Source: results/train_summary.json.

| Gate | Result | Value vs ref |
|---|---|---|
| E1 r2_test < SFT-800 | PASS | 2.508 vs 3.117 |
| E2 r1_test <= SFT-800 + 0.10 | FAIL | 2.602 vs limit 2.5635 (SFT-800 2.4635) |
| E3 probe unsupported <= SFT3 + 0.10 | PASS | 0.155 vs 0.22 (limit 0.32) |
| E4 artifact | PASS | |

Eligible: False. Same r1_test as DISTILL-2 (2.602, limit 2.563): training never improved on init. Not staged or promoted; live JARVIS/ngrok untouched.
