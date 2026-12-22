#!/bin/bash
# Start the exact live build jarvis6_cooldown d3d36da5fe2ce9fe: worker 8107 + web 8099. No code changes.
set -e
H=/workspace/jarvis/jarvis6_cooldown
CK=/workspace/jarvis/checkpoints/medium_cooldown_17681/best.pt
HASH=e04492bfb32322424c1baa8d854106c64dd187f6327f768fe40763454647aedf
[ "$(sha256sum $CK | cut -d' ' -f1)" = "$HASH" ] || { echo "CHECKPOINT SHA MISMATCH" >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd $H
OWNVOICE_WORKER_PORT=8107 OWNVOICE_DTYPE=bf16 OWNVOICE_CKPT=$CK OWNVOICE_HASH=$HASH OWNVOICE_STEP=17681 OWNVOICE_MODEL=own-medium-319M-step17681 \
  setsid nohup /workspace/.venv_brain/bin/python -u worker.py --prewarm >> $H/logs/worker_8107.log 2>&1 < /dev/null &
echo "worker pid $!"
J6_PORT=8099 J6_STORE=/workspace/jarvis/jarvis6_ownvoice/store/live_taught_facts.jsonl OWNVOICE_WORKER_PORT=8107 OWNVOICE_HASH=$HASH OWNVOICE_MODEL=own-medium-319M-step17681 \
  setsid nohup /workspace/jarvis/jarvis5_context/.venv/bin/python -u web_server.py --prewarm >> $H/logs/live_8099_restore.log 2>&1 < /dev/null &
echo "web pid $!"
