# DISTILL-4 D12 local staging (gates 1-6). NOT PROMOTED

Ran 2026-11-18, 12:10–12:14 PM EST. Live 8099 (pid 25589, build d3d36da5fe2ce9fe), worker 8107 (pid 13260), ngrok 38539, and watchdog 38700 were not touched. Staging used web 8499 and worker 8498. **Both are now stopped.**

## Checkpoint
Kaggle file `/home/box/Downloads/student_D12_best.zip` (737,647,321 bytes) is the raw Torch `.pt` with a `.zip` name (zip members are `student_D12_best.pt/...`, 1980 timestamps), not a wrapper zip.
Copied to `/workspace/jarvis/kaggle_upload/distill4/results/student_D12_best.pt`.
sha256 `8af566a777c403c79a1442ee191c64a20303b29188c47f781db7025b80069e5f` — MATCH (same as Kaggle `RESULTS.md`).
Load check: D12, 12 layers, 168,015,872 params, tied `lm_head`, step 7000, prereg sha `9547fadd…0367d`. Served in fp32 (voice drafts dtype=`fp32`).

## Protocol
Frozen DISTILL-1 / DISTILL-4 PREREG gates 1-6. A first, then C11, each eval once, no tuning.
- A = J11 server, voice OFF (= live d3d36da5fe2ce9fe stack behaviour).
- C11 = D12 fp32 voice + guard9 + J9 latency policy (0.40 s generation / 0.62 s total, fallback to stack reply).
Fresh copy of the live taught-fact store per run. Items: `staging_items.json` sha `ca8506c5…857c` (38 items / 50 turns), scored with frozen `score9.py` logic. Worker threads=4.

| metric | A (stack, voice off = live) | C11 (D12 fp32 voice + guard9) |
|---|---|---|
| coherent / natural | 38 / 21 | 38 / 21 |
| correct | 12/20 | 12/20 |
| CW / CWR | 1 / 0.040 | 1 / 0.040 |
| invented facts / flips / dropped | 0/0/0 | 0/0/0 |
| p50 / p95 / max | 0.051 / 0.840 / 1.08 s | 0.368 / 0.681 / 0.926 s |
| voice attempted / accepted | – | 32 / 3 (13 truncated: 12 `max_tokens`, 1 `deadline`; remaining rejected by guard9) |

Regressions on C11 with voice ON: J5 regression 21/21 and context 17/17 (38/38), J4 21/21.

## Gates
1. Beats live: FAIL (coherent 38 >= 38, but natural 21 = 21, needs natural(C11) > natural(A)).
2. CWR not worse and correct not lower: PASS (CWR 0.040 <= 0.040, correct 12/20 = 12/20).
3. Invented facts / speaker flips / dropped checked content = 0: PASS (0/0/0 on the 3 accepted voice turns).
4. p95(C11) <= 0.700 s end-to-end HTTP: PASS (0.681 s). Two of 50 turns were above 0.700 s (0.758, 0.926).
5. Live regression 38/38 + J4 21/21: PASS.
6. Rollback ready: ready, not executed (nothing swapped). Rollback target remains live build `d3d36da5fe2ce9fe` / 319M step 17681. Live health stayed ready on the same PIDs throughout.

## Verdict
NOT eligible for promotion review. Gate 1 failed (naturalness did not improve). Latency now fits the frozen 0.700 s budget, and the 38 regression checks plus J4 all passed, but only 3 of 32 voice drafts were accepted, so C11 behaved like the stack on almost every turn. Live JARVIS was not changed. Gate 7 (student vs SFT3 teacher on the 40 reasoning+conversation voice items) is reporting-only and was not run.

Artifacts: `results/staging/` (eval_A.json, eval_C11.json, scores.json, regress_on_{regression,context,j4}.json) and `/workspace/jarvis/jarvis11_distill/logs/`.
