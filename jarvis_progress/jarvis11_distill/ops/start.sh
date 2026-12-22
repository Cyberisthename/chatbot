#!/bin/bash
# usage: start.sh <run_name> [default_voice off|sft]
# staging web 8499, worker 8498; never live ports 8099/8107; ngrok/watchdog untouched
set -e
H=/workspace/jarvis/jarvis11_distill
CKPT=/workspace/jarvis/kaggle_upload/distill4/results/student_D12_best.pt
HASH=8af566a777c403c79a1442ee191c64a20303b29188c47f781db7025b80069e5f
mkdir -p "$H/logs/$1" "$H/store"
cp /workspace/jarvis/jarvis6_ownvoice/store/live_taught_facts.jsonl "$H/store/staging_taught_facts.jsonl"
cd "$H"
J11_CKPT=$CKPT J11_HASH=$HASH J11_STEP=7000 J11_MODEL=own-d12-168M-distill4 J11_WORKER_PORT=8498 J9_THREADS=4 \
 setsid nohup /workspace/.venv_brain/bin/python -u worker11.py > "logs/$1/worker_8498.log" 2>&1 < /dev/null & echo $! > "logs/$1/worker.pid"
J8_HASH=$HASH J8_MODEL=own-d12-168M-distill4 J8_RUN=$H/logs/$1 J8_WORKER_PORT=8498 J8_PORT=8499 J8_STORE=$H/store/staging_taught_facts.jsonl STAGING_DEFAULT_VOICE=${2:-off} \
 setsid nohup /workspace/jarvis/jarvis5_context/.venv/bin/python -u web_server11.py > "logs/$1/web_8499.log" 2>&1 < /dev/null & echo $! > "logs/$1/web.pid"
echo "started run=$1 voice=${2:-off} web_pid=$(cat logs/$1/web.pid) worker_pid=$(cat logs/$1/worker.pid)"
