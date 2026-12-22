# RAW MODEL IS LIVE (cooldown step 17681)

Verified 2026-11-10, 8:27 AM ET (America/New_York). Same public link: https://borrowing-cackle-studio.ngrok-free.dev

`/raw` now talks to the owned 319M **cooldown checkpoint step 17681** (Kaggle jarvis-medium-cooldown, val CE 3.0886, fair bpb 1.6164). This is continued pretraining, **not chat-trained**. Replies stay unverified and may be nonsense. `/jarvis` or `/voice off` restores normal J5. `/voice own` stays guarded and still rejects drafts, falling back to J5. Normal J5 is still the default for facts.

Build `d3d36da5fe2ce9fe` (wrapper dir `/workspace/jarvis/jarvis6_cooldown/`); live pid 226003; worker pid 217105 on 127.0.0.1:8107.
Checkpoint `/workspace/jarvis/checkpoints/medium_cooldown_17681/best.pt` sha256 `e04492bfb32322424c1baa8d854106c64dd187f6327f768fe40763454647aedf`.
Tokenizer unchanged (`56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492`). J5 build still `648aead50269f4e3`.

## Actual live-server checks (post-swap on 127.0.0.1:8099)

- J5 38/38
- J4 21/21
- raw 8/8 (max 7.564 s)
- voice 22/22 (11 attempts, 0 accepted, max 3.110 s)
- ngrok OAuth redirect 302 to idp.ngrok.com (ngrok pid 205040 and watchdog `/tmp/ngrok_watch2.sh` pid 93492 were not stopped or restarted)
- frozen sources unchanged (70 files, including original J6 web_server.py / worker.py / guard.py and frozen J5/J4/J3/J1)
- taught-fact store unchanged (`b50149e9d99cb6e63cfda6713094dc46a83f2a91bf666d86818eeb68a59f7608`)
- swap downtime 0.284 s
- default path still answers `whats 3+3` with `6` (J5)

Previous build `1208a9a92d86bfe5` + step 14500 worker were retired after gates passed. Old checkpoints under `/workspace/jarvis/checkpoints/medium_v3/` were not modified.

## Rollback

Restore the previous live wrapper and the step-14500 319M (same taught-fact store; does not touch ngrok):

```
/workspace/jarvis/jarvis5_context/.venv/bin/python /workspace/jarvis/jarvis6_cooldown/ops/rollback.py
```

This prewarms original J6 (`/workspace/jarvis/jarvis6_ownvoice/`, build `1208a9a92d86bfe5`) plus `/workspace/jarvis/checkpoints/medium_v3/best.pt`, runs the same live-server checks on a standby port, then swaps 8099. During this deploy, that standby already passed J5 38/38 and J4 21/21 before the swap; it was not executed as a full swap-back because the new build passed.

## Live isolated `/raw` exchanges (fresh session each turn, 8:28 AM ET)

User: hi
[raw 319M] hi. 8:1, 6:13
Acts to the Pages:
Japanese (Japanese): a. 6:12, 13:13
Latency: 3.887 s

User: how are you
[raw 319M] how I've been doing?
Jonze: how do you change the
Salvation Army to fight the Soviet Union?
July 26, 2019
Date: Nov. 9, 2019
Date: Nov. 8
Latency: 5.489 s

User: What is your name?
[raw 319M] That is, you have a choice. You do not need to know everything. You can’t be a researcher. It’s the best choice. You do have a choice. You want your friends to be in the same position.
And so, you can’t be a
Latency: 5.544 s

User: What color is the sky?
[raw 319M] He was walking by the river, and he looked in the sky. He looked right, and he said, "I hear you here." He said, "All the earth is blue. I hear you here." He said, "All the earth is blue
Latency: 5.332 s

User: whats 2+2
[raw 319M] I know that I can't imagine that I can't imagine it.
- The second part of the text is the "move" of a text. It's a kind of text.
- That's how the second part of the text is the "move" of a
Latency: 5.692 s

## Comparison with the previous raw model

These are still untrained-for-chat continuations. The cooldown run lowered validation loss (3.206 → 3.089) and fair bits/byte on human chats (1.66 → 1.62), but it did not teach conversation, so `/raw` is still often book-like, repetitive, or off-topic.

Same isolated first-turn prompts on the **previous live model (step 14500, `/workspace/jarvis/checkpoints/medium_v3/best.pt`)** captured on this host just before the swap:

- hi → `hi / Java: hi / Java:` (2.025 s, stopped on repetition)
- how are you → `how are you / JOS: how are you / JOS: how can I be a user` (this one was in a continued session, so it was biased by the "hi" history)
- What is your name? (same continued session) → kept looping `how are you / JOS:`

Offline single-turn generations from **step 14681** (local full checkpoint, model weights only; same decoding settings) were also not conversational, for example:

- hi → `I had just got this news. You have a PDF to know about it. What's up on the world?...`
- What is your name? → `That is, your name is your name. We have a common name for this term...`
- What color is the sky? → drifted into "the sky has a different color..." then a "Jupiter:" speaker loop

The new step-17681 replies are different text, sometimes a bit longer before they loop, but they are not clearly more helpful as a chatbot. Human chat SFT is the step meant to change that.
