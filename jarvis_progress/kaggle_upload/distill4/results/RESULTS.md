# DISTILL-4 results (Kaggle lanneryen/jarvis-distill4 v1, 2026-11-18)
Prereg sha 9547fadd455a4ff3dc4329223d88b281e5aa77fe91d05e4f49be39903100367d (matches summary).
Run: 2h56m49s, T4x2, D12 student (168.0M params), stop=time_budget, 8052 steps, best_step 7000.
Eligibility: E1 PASS, E2 PASS, E3 PASS, E4 PASS -> eligible=true.
- r2_test_ce 2.430 (SFT800 3.117, SFT3 teacher 2.573)
- r1_test_ce 2.510 (limit 2.563; DISTILL-2 was 2.602 = fail; SFT800 2.463)
- probe_unsupported_rate 0.115 (SFT3 teacher 0.22), exact_copy 0.11, empty 0
- checkpoint student_D12_best.pt sha256 8af566a777c403c79a1442ee191c64a20303b29188c47f781db7025b80069e5f (on Kaggle, not downloaded)
Not promoted or staged; live JARVIS untouched. Next: download checkpoint, run frozen local staging gates 1-6, then Lanner review.
