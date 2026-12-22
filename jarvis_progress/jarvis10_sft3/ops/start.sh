#!/bin/bash
# usage: start.sh <run_name> [default_voice off|sft]   (staging web 8399, worker 8398; never live ports)
set -e
H=/workspace/jarvis/jarvis10_sft3
cp /workspace/jarvis/jarvis6_ownvoice/store/live_taught_facts.jsonl $H/store/staging_taught_facts.jsonl
FP=$(python3 -c "import hashlib;print(hashlib.sha256(b'7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623+788cf98c15266958fbb8658a0e08a7aaade589814d8853d4a214688f8538f1e7').hexdigest())")
mkdir -p $H/logs/$1;cd $H
J8_CKPT=/workspace/jarvis/checkpoints/medium_sft_800/best.pt J8_HASH=7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623 J8_STEP=800 J8_MODEL=own-medium-319M-sft800 J10_WORKER_PORT=8398 \
 setsid nohup /workspace/.venv_brain/bin/python -u worker10.py > logs/$1/worker_8398.log 2>&1 < /dev/null & echo $! > logs/$1/worker.pid
J8_HASH=$FP J8_MODEL=own-medium-319M-sft800+sft3-lora915 J8_RUN=$H/logs/$1 J8_WORKER_PORT=8398 J8_PORT=8399 J8_STORE=$H/store/staging_taught_facts.jsonl STAGING_DEFAULT_VOICE=${2:-off} \
 setsid nohup /workspace/jarvis/jarvis5_context/.venv/bin/python -u web_server10.py > logs/$1/web_8399.log 2>&1 < /dev/null & echo $! > logs/$1/web.pid
