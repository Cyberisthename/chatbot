#!/bin/bash
# usage: start.sh <run_name> [default_voice off|sft]   (staging web 8299, worker 8298; never live ports)
set -e
H=/workspace/jarvis/jarvis9_guard
cp /workspace/jarvis/jarvis6_ownvoice/store/live_taught_facts.jsonl $H/store/staging_taught_facts.jsonl
export J8_CKPT=/workspace/jarvis/checkpoints/medium_sft_800/best.pt J8_HASH=7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623 J8_STEP=800 J8_MODEL=own-medium-319M-sft800 J8_RUN=$H/logs/$1 J8_WORKER_PORT=8298 J8_PORT=8299 J8_STORE=$H/store/staging_taught_facts.jsonl STAGING_DEFAULT_VOICE=${2:-off}
mkdir -p $H/logs/$1;cd $H
setsid nohup /workspace/.venv_brain/bin/python -u worker9.py > logs/$1/worker_8298.log 2>&1 & echo $! > logs/$1/worker.pid
setsid nohup /workspace/jarvis/jarvis5_context/.venv/bin/python -u web_server9.py > logs/$1/web_8299.log 2>&1 & echo $! > logs/$1/web.pid
