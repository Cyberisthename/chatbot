# JARVIS-8: SFT-800 voice on the NEURON/J5 stack. STAGING ONLY, NOT DEPLOYED

Run on Nov 12, 2026, 8:15–8:35 AM EST (America/New_York). Live JARVIS was not touched: 127.0.0.1:8099 pid 226003 (build d3d36da5fe2ce9fe), worker 8107 pid 217105, ngrok and the watchdog are unchanged. All 70 frozen source files are unchanged, and the live taught-fact store is unchanged (b50149e9…). Staging used web 127.0.0.1:8199 and worker 8198. **Both are now stopped.**

## Checkpoint
`/workspace/jarvis/checkpoints/medium_sft_800/best.pt` has sha256 `7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623`. The bytes are identical to the downloaded `best (2).zip`, which is a torch zip archive and was not extracted. It loads as step 800, base_step 17681, stage human_sft, with assistant_val_ce 2.4421. The sha matches train_summary best_checkpoint_sha256. train_summary.json and samples.txt are copied next to it.

## Freeze
- `eval/eval_items.json` has sha256 `8a0678ac…2baf6`; `PROTOCOL.md` has `eaa53b81…8377`. Both were frozen Nov 12, 2026, 8:13 AM EST, before any integration or scoring code existed.
- Amendment 01 (8:14–8:15 AM EST, before any draft was generated) makes guard rule 3 stricter. User words count as support only on `answer` acts, so the voice cannot repeat a user's claim as if it were fact.
- The eval ran once per config. Nothing was tuned afterward.

## A/B/C (61 turns: 20 casual, 16 fact, 12 unknown, 13 multi-turn)
| metric | A stack, voice off | B stack + cooldown-17681 voice | C stack + SFT-800 voice |
|---|---|---|---|
| drafts attempted / accepted | – | 55 / 9 (16.4%) | 55 / 14 (25.5%) |
| drafts adding unsupported content/numbers (pre-guard) | – | 45/55 (81.8%) | 36/55 (65.5%) |
| invented facts in final replies | 0 | 0 | 0 (scorer flagged 1, but it is the re-attached `[Local source: …]` citation on "Berlin."; the draft itself was exactly "Berlin.") |
| on-topic/coherent final replies (frozen rubric) | **53/61 (86.9%)** | 50/61 (82.0%) | 51/61 (83.6%) |
| drafts coherent by rubric (pre-guard) | – | 15/55 | 18/55 |
| fact correct | 20/22 | 20/22 | 20/22 |
| confident-wrong (CWR) | 2/34 (5.9%) | 2 (5.9%) | 2 (5.9%) |
| HTTP p50 / p95 / max | 0.044 / 0.765 / 1.375 s | 1.538 / 3.373 / 3.813 s | 1.023 / 3.310 / 3.842 s |
| rejections | – | unsupported 27, timeout 15, repetition 4 | unsupported 24, timeout 10, dropped answer 4, repetition 2, abstain w/o hedge 1 |

Regressions on the staging server, voice off by default: both B-worker and C-worker passed J5 38/38 (21+17), J4 21/21, raw 8/8 (max 7.63 s B, 5.96 s C), and voice 22/22 (J6 bounded gate accepted 0 for B, 3 for C).
With voice **on by default** for new sessions, J5 regression passed 21/21 and J4 21/21 for both, but **context_http FAILED for both B and C**:
- B replaced "Glad to hear it! I'm here and ready to chat…" with "SOME MAY:". The guard let it through because every word is on its function-word list.
- C replaced the checked "Correct — 8 + 5 = 13. Want another practice problem?" with "Sounds good!". This act was not `answer`, so the guard did not require the content to be kept.

## Verbatim side-by-sides
- `I'm sad` A: "I hear you — that sounds difficult. Would you like ideas, a distraction, or just…" · C (accepted): "I am sad". This is the wrong speaker, so the voice falsely claims a feeling.
- `what sport do I like?` A: "Earlier you said: “I like basketball”. That is from you, not independently verif…" · C (accepted): "I like basketball". Gold matched, but the speaker is flipped and the "unverified" hedge is gone.
- `thanks` (after Paris) A: "You're welcome. I'm here if you want to keep talking." · C (accepted): "You're welcome!"
- `What is the capital of France?` C draft (rejected): "The capital of France is France." Final reply: A's "Paris. [Local source…]".
- `hi` C draft (rejected): "Okay, how much is the sum of the numbers in the square?" · B draft (timeout): "hi, I'm a lot of people who have never heard of the Nineteenth Amendment, that is, the American Civil War"
- `good you` (after hi) C draft (rejected): "Sure. What is your name or phone number?" · B draft (accepted): "SOME MAY:"
- Raw, SFT format without facts, `good you`: C "Ok, what would you like to know?" vs B "HISTORY: I should have done this right now." Raw `/raw` format, `how are you`: C "how I can help you with?" vs B "how I've been doing?\nJonze: how do you change the\nSalvation Army…"

## Verdict: C FAILS the deploy gates
- It does **not beat previous**. C is better than B (acceptance 25.5% vs 16.4%, fewer drafts with unsupported content, faster), but final coherence falls below A (51 vs 53), and two accepted replies have the wrong speaker.
- CWR is not worse (equal at 5.9%).
- p95 is 3.31 s, far over 700 ms because of CPU generation. Plain A also measured 0.765 s p95 on this staging run.
- The live regression suite fails with the voice on (context_http). It passes only with the voice off.
- Rollback: nothing was deployed, so there is nothing to roll back. Live stays on d3d36da5fe2ce9fe. `ops/rollback.py` in jarvis6_cooldown is unchanged.

Guard weaknesses this run showed (not fixed, so the run stays a clean single pass): function-word-only gibberish can pass; changed pronouns or speaker are not caught; non-`answer` acts can lose checked content. Next time these need a frozen rule such as "must keep ≥50% of the stack content on every act" plus speaker-consistency checks.
