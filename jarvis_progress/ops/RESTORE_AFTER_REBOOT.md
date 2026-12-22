# Restore live JARVIS after a box reboot

Live build: `jarvis6_cooldown` build `d3d36da5fe2ce9fe` (web 127.0.0.1:8099, worker 127.0.0.1:8107,
checkpoint `/workspace/jarvis/checkpoints/medium_cooldown_17681/best.pt`, sha256 `e04492bf…647aedf`,
store `/workspace/jarvis/jarvis6_ownvoice/store/live_taught_facts.jsonl`).
Public URL: https://borrowing-cackle-studio.ngrok-free.dev (ngrok Google OAuth; healthy = HTTP 302 to idp.ngrok.com).

A reboot wipes /tmp. The project venv `jarvis5_context/.venv` was ALSO missing after the 2026-11-12 reboot.
Everything below lives under /workspace so it survives.

## 0. Check what's down
```
curl -s -m3 127.0.0.1:8099/health | head -c 200; echo
curl -s -o /dev/null -w '%{http_code}\n' https://borrowing-cackle-studio.ngrok-free.dev
pgrep -af "web_server.py|worker.py|tools/ngrok|ngrok_watch"
```

## 1. Rebuild the web venv if missing (~2 min)
```
cd /workspace/jarvis/jarvis5_context
[ -x .venv/bin/python ] || { python3 -m venv .venv && \
  .venv/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && \
  .venv/bin/pip install -q -r /workspace/jarvis/ops/j5_venv_requirements.txt; }
```
(Needs torch + tokenizers, or /health shows `load_errors: BM25`.) The worker uses `/workspace/.venv_brain/bin/python` (torch 2.15 cpu).

## 2. Start worker + web (verifies checkpoint sha first)
```
bash /workspace/jarvis/ops/start_jarvis.sh
sleep 60; curl -s 127.0.0.1:8099/health | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['ready'],d['build'],d['load_errors'])"
```
Expect `True d3d36da5fe2ce9fe {}`.

## 3. Live checks (38 J5 + 21 J4 + raw 8 + voice 22) and frozen-file check
```
cd /workspace/jarvis/jarvis6_cooldown/ops && /workspace/jarvis/jarvis5_context/.venv/bin/python -c "
from common import *
print(all_checks(8099,'restore'))
print('frozen_ok',frozen_ok(json.loads((H/'ops/frozen_before.json').read_text())),'store',sha(STORE))"
```
NOTE: `/raw` must make 60 tokens in 9 s. If the box is busy (load average much higher than 8), raw times out.
Lower the priority of batch jobs (`renice -n 10 -p <pids>`), or pause them for the check
(`kill -STOP <pids>` … `kill -CONT <pids>`).

## 4. ngrok tunnel + watchdog
Binary: `/workspace/tools/ngrok/ngrok`. If it's missing:
`mkdir -p /workspace/tools/ngrok && cd /workspace/tools/ngrok && curl -sSL https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz | tar xz`
The authtoken comes from the injected env var `NGROK_AUTHTOKEN`. It is never written to disk. Never print it.
The config `/workspace/jarvis/ops/ngrok.yml` sets `crl_noverify: true`; without it, the box network breaks CRL fetches and the session fails.
The policy `/workspace/jarvis/ops/policy.yaml` is Google OAuth.
```
bash /workspace/jarvis/ops/start_ngrok.sh
setsid nohup bash /workspace/jarvis/ops/ngrok_watch.sh >/dev/null 2>&1 </dev/null &
sleep 8; curl -s -o /dev/null -w '%{http_code} %{redirect_url}\n' https://borrowing-cackle-studio.ngrok-free.dev | sed 's/?.*//'
```
Expect `302 https://idp.ngrok.com/oauth2/authn`. The watchdog log is `ops/ngrok_watch.log` and the ngrok log is `ops/ngrok.log`.
The watchdog restarts only the pid in `ops/ngrok.pid`: if that pid dies, or after 3 consecutive non-302 checks 30 s apart.
Never stop ngrok otherwise.
