# JARVIS-9 guard: results (staging only, not deployed)

## Frozen eval
- eval/eval_items.json sha256 a0810c2c81e6c079bdcab3c50546912ce3a9ec38121007ab80d498b2cb506132
- eval/PROTOCOL.md sha256 d302040248ba67c26d692fce8524b64ac4a5e5dbb05e38cc7aab7c6421928590
- Frozen 2026-11-12 08:40 AM EST (13:40 UTC). 61 items / 75 turns, 0 overlap with J8 prompts.
- Code freeze 09:06 AM EST (CODE_FREEZE.sha256); Amendment 01 (build header fix, j8.BUILD=BUILD) and CODE_FREEZE_2 at 09:09 AM EST, before the C9 run. A was not rerun.

## A vs C9 (single run, load avg ~26-28)
| Metric | A (voice off) | C9 (SFT-800 + guard9) |
|---|---|---|
| Coherent / natural | 58/75 / 37/75 | 58/75 / 37/75 |
| Correct | 17/27 | 17/27 |
| Confident-wrong / CWR | 3 / 0.081 | 3 / 0.081 |
| Invented facts / speaker flips / dropped checked content | 0/0/0 | 0/0/0 |
| p50 / p95 / max latency | 0.155 / 2.467 / 3.339 s | 0.159 / 2.206 / 3.207 s |
| Voice attempted / accepted | - | 49 / 0 (7 timeout, 42 worker-busy 429) |

C9 final replies were identical to A on 75/75 turns: the worker never finished a draft within the 0.62 s budget, so every attempt fell back to the grounded reply.

## Gate verdict: FAIL (do not deploy)
- Beats A on coherence/naturalness: no (equal).
- CWR not worse: pass (equal).
- 0 invented facts: pass.
- p95 <= 700 ms: fail (2.21 s; even voice-off A is 2.47 s under current box load).
- Regressions with voice ON (port 8299): J5 21 + context 17 pass, J4 21 pass. raw 8 and voice 22 fail only on their final "default-off" assertion, which is expected by design when the server runs default-on. The raw generation checks passed.
- Regressions with voice OFF: J5 21+17, J4 21 and voice 22 pass. raw fails because the CPU-starved worker returns no text.

## Latency, honestly
Under the current load (other agents' flybrain/physics jobs, load 16-37), the 319M model on CPU runs at ~2-3 s per token. A <=700 ms voiced reply isn't achievable now. The guard's 0.62 s cap limits how much time the voice adds, but it means the voice never speaks. On an idle 8-core AMX box, a 16-token draft might fit, but that has not been measured here. Realistic options: voice only short social turns (already the eligibility rule), use the exact-prompt cache, precompute drafts for common greetings offline, or run a smaller distilled model.
KV cache check: fp32 KV-cached vs full forward max abs logit diff ~1e-5 (logit scale 9.8). bf16 diffs are rounding; argmax agreed 12/12.

## Exploratory (NOT a gate; decided after the frozen run; stopped at 16/49 to free RAM)
SFT-800 drafts with no time budget (median ~37 s each): guard9 accepted 1/16, guard8 alone accepted 6/16.
- "hello there" -> "Ok, let's get checked!" (rejected: unsupported content)
- "sup" -> "sup" (guard9 rejected as an echo; guard8 accepted)
- "how's it going" -> "How can I help you?" (guard9: filler only; guard8 accepted)
- "see you later" -> "I'll put the number in the box." (rejected)
- "I'm angry at my brother" -> "I'm sorry for not being angry at my brother." (guard9 rejected; guard8 ACCEPTED, the speaker flip that guard9 exists to stop)
- "I feel stressed" -> "I'm sorry, but I'm not stressed. Is there anything else I" (rejected)
- "you're awesome" -> "How's your day going?" (accepted by both)
Conclusion: the SFT-800 voice is not yet good enough to add value. guard9 is doing its job by blocking flips, filler, echoes and truncated drafts.

## Stack-level misses (same in A and C9; outside the voice layer)
- Recall of what the user taught abstains: cat's name, best friend, brother's age, where I live. Only "what instrument do I play?" recalls.
- "my favorite color is green" and the follow-up get the disabled-opinion-module message.
- Starry Night, penicillin and "what organ do humans think with" abstain.
- "is 7*8 = 54?" abstains instead of correcting.
- "you're awesome" gets a generic greeting, and "I'm good thanks" gets "You're welcome...".
- Q04 (largest planet) returns a long, off-target Solar System definition.

Staging servers 8298/8299 are stopped. Live 8099/8107 and ngrok were not touched.
