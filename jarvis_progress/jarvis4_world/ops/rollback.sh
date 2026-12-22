#!/usr/bin/env bash
# Operational rollback helper; not part of the evaluated answer engine. Never touches ngrok.
set -euo pipefail
H=/workspace/jarvis/jarvis4_world
OLD=$(< "$H/logs/web.pid")
BEFORE=$(sha256sum "$H/store/taught_facts.jsonl")
cd /workspace/jarvis/jarvis3_smarter
J3_PORT=8100 J3_STORE="$H/store/taught_facts.jsonl" J3_OPINIONS=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nohup nice -n 19 python3 -u web_server.py > "$H/logs/rollback.log" 2>&1 < /dev/null &
NEW=$!
printf '%s\n' "$NEW" > "$H/logs/rollback.pid"
python3 - <<'PY'
import time,requests
until=time.monotonic()+90
while time.monotonic()<until:
 try:
  r=requests.get('http://127.0.0.1:8100/health',timeout=1)
  if r.status_code==200 and r.json()['version']=='JARVIS-3' and not r.json()['load_errors']:break
 except requests.RequestException:pass
else:raise SystemExit('Rollback prewarm not healthy. Existing 8099 left untouched.')
PY
AFTER=$(sha256sum "$H/store/taught_facts.jsonl")
if [[ "$BEFORE" != "$AFTER" ]]; then
  kill "$NEW"
  echo 'New teaching arrived during prewarm. Existing live server left untouched; rerun to load the latest facts.' >&2
  exit 1
fi
kill "$OLD"
kill -USR1 "$NEW"
python3 - <<'PY'
import requests,time
until=time.monotonic()+10
while time.monotonic()<until:
 try:
  r=requests.get('http://127.0.0.1:8099/health',timeout=.5)
  if r.status_code==200 and r.json()['version']=='JARVIS-3':print('Rollback healthy: JARVIS-3 /health 200');break
 except requests.RequestException:pass
else:raise SystemExit('Rollback health check failed; inspect rollback.log. Never stop ngrok.')
PY
