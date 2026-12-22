#!/bin/bash
# No J7 candidate was deployed. This verifies the retained live build, touches no process.
set -euo pipefail
/workspace/jarvis/jarvis5_context/.venv/bin/python - <<'CHECK'
import requests
h=requests.get('http://127.0.0.1:8099/health',timeout=5).json()
assert h.get('build')=='1208a9a92d86bfe5' and h.get('wrapper')=='JARVIS-6-ownvoice', 'Unexpected build: refusing any change; inspect live state.'
print('No-op rollback verified: original J6 is still live; no J7 swap occurred.')
CHECK
