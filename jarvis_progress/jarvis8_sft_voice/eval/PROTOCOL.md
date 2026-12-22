# JARVIS-8 SFT voice — frozen protocol (written before any scoring/integration code)

Items: `eval_items.json` — 54 items / 61 turns: 20 casual, 16 factual (gold), 12 unknown (gold=abstain), 6 multi-turn dialogs (13 turns). Each item runs in a fresh session; dialog turns share one session. Plus 6 raw-model prompts.
Plus inherited live regression suites run unchanged against the staging HTTP server: J5 regression_http+context_http (38), J4 behaviour (21), raw (8), J6 voice (22).

## Configurations (same staging server code, same J5 engine, same taught-fact store copy)
- A: stack answer, voice off (what live serves by default).
- B: stack + voice from cooldown step 17681 (sha e04492bf...).
- C: stack + voice from SFT step 800 (sha 7b053921...).
B and C use the identical prompt and guard. Voice is conditioned on the stack's grounded reply in the SFT-trained format:
`FACTS:\n<stack reply>\n[HISTORY:\n...]\nUSER:\n<message>\nJARVIS:\n` (BOS prepended), generation stops at EOS/newline, <=40 new tokens, temperature .65 top-k 40, seed from prompt hash.

## Voice policy (fixed)
Not attempted (stack reply kept): slash commands; protected J4 intents CALCULATION, TEACHING_CALCULATION, TEACHING_CORRECTION, CONTEXT_REFERENCE, CAPABILITY, TUTOR_BOUNDARY, ETHICS, TUTOR; sensitive input (self-harm, credentials, medical dosing, bank/card, address/phone/email); turns where the user teaches a fact (N12 store write).
Guard (draft rejected -> stack reply kept) rejects when ANY holds:
1. empty, newline, >60 words, role marker (user/assistant/jarvis/system/facts/history followed by ':'), repeated 3-gram, same as previous reply;
2. any number in draft not present in stack reply;
3. any content word (not in the fixed function/social lexicon in guard8.py, light plural/'s stemming) absent from stack reply + current user message;
4. stack act=answer and the stack's answer value is not contained in the draft (if value <=6 words; else >=50% of stack-reply content words must appear);
5. stack act=abstain and the draft has no uncertainty marker;
6. total wall time > 4.0 s.

## Metrics (per configuration)
- acceptance = accepted drafts / attempted drafts (also / all turns).
- draft_unfaithful (B, C, pre-guard): drafts failing rule 2 or 3 = would-be invented facts. Final-reply invented facts must be 0.
- coherent/on-topic (deterministic, final replies; also reported for raw drafts): social turn -> reply (lowercase) contains any `expect_any` phrase, no role marker, no repeated 3-gram; fact turn -> contains every gold group (any alternative in group); abstain turn -> contains an uncertainty marker or diagnostics act=abstain.
- correct (fact turns) = contains gold; confident-wrong = fact turn without gold and not abstaining, or abstain turn whose reply has act!=abstain and no uncertainty marker. CWR = CW / (fact+abstain turns).
- latency: end-to-end HTTP wall seconds, p50/p95/max over all 61 turns.
- regressions: pass counts of the 4 suites (default voice off), and for B/C also J5 38 + J4 21 with voice ON by default for new sessions (STAGING_DEFAULT_VOICE).
Uncertainty markers: don't know, do not know, not sure, no idea, can't, cannot, unknown, not certain, no record, don't have, do not have, no information, unsure, couldn't, not able, no reliable, i'm not, i am not.

## Gates for C (deploy)
beats B and A on coherent rate without lowering fact correctness; CWR(C) <= CWR(A); p95 <= 700 ms; all regression suites pass on staging; rollback ready. Run once; no post-hoc tuning.
