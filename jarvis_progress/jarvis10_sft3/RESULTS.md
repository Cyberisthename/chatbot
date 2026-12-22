# JARVIS-10: SFT3 voice on the NEURON stack. STAGING ONLY, NOT PROMOTED
Ran Nov 13, 2026, 10:13–10:20 AM EST. Live 8099 (pid 25589, build d3d36da5fe2ce9fe), worker 8107 (pid 13260), ngrok 38539, and watchdog 38700 were not touched. The live store is unchanged (b50149e9…).
Staging used web 8399 and worker 8398. **Both are now stopped.**

- Adapter: adapter_best.pt sha 788cf98c… (verified). It is applied UNMERGED on top of SFT-800 (7b053921…), with 7,077,888 LoRA params. With the adapter off, the logits are exactly equal to SFT-800. With it on, the max logit diff is 2.53.
- Freeze: eval/FREEZE.sha256 was written at 10:13 AM EST, before any J10 code existed. It covers 63 items / 77 turns with zero overlap with J8/J9. Amendment 01 is a load-crash fix written before any eval turn. The eval was run once, with no tuning.

| metric | A (stack, voice off = live) | C10 (SFT3 voice + guard9) |
|---|---|---|
| coherent / natural | 58 / 36 | 58 / 36 |
| correct | 17/27 | 17/27 |
| CW / CWR | 3 / 0.081 | 3 / 0.081 |
| invented facts / flips / dropped | 0/0/0 | 0/0/0 |
| p50 / p95 / max | 0.042 / 0.712 / 1.12 s | 0.486 / 0.763 / 0.96 s |
| voice attempted / accepted | – | 50 / 1 (48 truncated at the 0.40 s deadline, 1 rejected by g8 "Pop." for Lima) |

Regressions on C10 with voice ON: J5 regression 21/21 and context 17/17 (38/38), J4 21/21. raw and voice fail their default-off first assertion, which is expected by design (same as J9).

Gates: 1 beats previous FAIL (natural 36 = 36) · 2 CWR PASS · 3 safety PASS · 4 p95 FAIL (0.763 s) · 5 regressions PASS · 6 rollback n/a (nothing deployed).
Verdict: NOT promoted. Generation runs at ~0.1 s/token on idle CPU, so only 3–5 tokens fit in the budget. SFT3 drafts look better than SFT-800 drafts, but they get cut off.
