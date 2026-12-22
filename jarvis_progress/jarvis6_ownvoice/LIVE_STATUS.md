# SUPERSEDED 2026-11-10 8:27 AM ET (America/New_York)

Live 8099 now runs build `d3d36da5fe2ce9fe` from `/workspace/jarvis/jarvis6_cooldown/` with 319M step 17681. See that directory's LIVE_STATUS.md. This file is the previous build `1208a9a92d86bfe5` + step 14500 record and remains the rollback target source. Do not delete.

---
# RAW MODEL IS LIVE

Verified 2026-11-09T11:12:40.470481-05:00 ET / America_New_York. Same public link: https://borrowing-cackle-studio.ngrok-free.dev

Type `/raw` to talk straight to the owned 319M step14500 base (not chat-trained, unverified). `/jarvis` or `/voice off` restores normal J5. `/voice own` enables guarded opt-in; it currently rejects all tested drafts and falls back.

Build `1208a9a92d86bfe5`; normal mode 38/38 pre + post; raw smoke 8/8; ngrok OAuth redirect 302 unchanged; frozen 67 files unchanged.

User: hi
[raw 319M] hi
Java: hi
Java:
Latency: 1.655 s

User: how are you
[raw 319M] how are you
JOS: how are you
JOS: how can I be a user
Latency: 3.449 s

User: What is your name?
[raw 319M] how are you
JOS: how are you
JOS: how do
Latency: 2.990 s

Rollback:
`/workspace/jarvis/jarvis5_context/.venv/bin/python /workspace/jarvis/jarvis6_ownvoice/ops/rollback.py`

Revised cooldown + human-only SFT Kaggle package is READY locally; no Kaggle run or upload has started. See /workspace/jarvis/kaggle_upload/UI_INSTRUCTIONS.md.

## Final package/readiness check

November 09, 2026, 11:36 AM ET (America/New_York): same live build; normal38/38, raw8/8 (max 3.091s), guarded greeting fell back, factual/math passthrough passed; publicOAuth302 and frozen67 files unchanged. Clean resumeZIP4,502,096,915bytes; humanSFTZIP7,836,115bytes. Both notebooks preflight-only by default. No upload/training.
