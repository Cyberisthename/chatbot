#!/bin/bash
# usage: start.sh <ckpt_dir_name> <hash> <step> <model> <run_name> [default_voice]
set -e
H=/workspace/jarvis/jarvis8_sft_voice
cp /workspace/jarvis/jarvis6_ownvoice/store/live_taught_facts.jsonl $H/store/staging_taught_facts.jsonl
export J8_CKPT=/workspace/jarvis/checkpoints/$1/best.pt J8_HASH=$2 J8_STEP=$3 J8_MODEL=$4 J8_RUN=$5 J8_WORKER_PORT=8198 J8_PORT=8199 STAGING_DEFAULT_VOICE=${6:-off}
mkdir -p $H/logs/$5
cd $H
setsid nohup /workspace/.venv_brain/bin/python -u worker8.py > logs/$5/worker_8198.log 2>&1 & echo $! > logs/$5/worker.pid
setsid nohup /workspace/jarvis/jarvis5_context/.venv/bin/python -u web_server.py > logs/$5/web_8199.log 2>&1 & echo $! > logs/$5/web.pid
