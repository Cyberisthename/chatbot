#!/usr/bin/env python3
"""Manual reversible rollback to frozen J4, latest explicit taught-file retained. No ngrok/watchdog actions."""
import os,signal,json,time,subprocess,hashlib,datetime,zoneinfo
from pathlib import Path
import requests
H=Path(__file__).resolve().parent.parent;BASE=H.parent/'jarvis4_world';rec=json.loads((H/'ops/deployment.json').read_text());store=Path(rec['store'])
def sha():return hashlib.sha256(store.read_bytes()if store.exists()else b'').hexdigest()
def health(port):
 try:r=requests.get(f'http://127.0.0.1:{port}/health',timeout=2);return r.json()if r.status_code==200 else None
 except requests.RequestException:return None
h=health(8099)
if h and h.get('build')=='c3eae928077bc2b1'and h.get('variant')=='understanding-only':print('Original J4 already live; nothing to roll back.');raise SystemExit(0)
assert h and h.get('build')==rec['build']and h.get('version')=='JARVIS-5','Unexpected live build; refusing to touch it';pid=rec['live_pid'];cmd=Path(f'/proc/{pid}/cmdline').read_bytes();assert str(H/'web_server.py').encode()in cmd,'Unexpected PID';assert not health(8101),'8101 occupied'
before=sha();env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',J4_PORT='8101',J4_LIBRARY='0',J4_OPINIONS='0',J4_STORE=str(store));f=(H/'logs/manual_rollback.log').open('ab');p=subprocess.Popen(['nice','-n','19','python3','-u',str(BASE/'web_server.py'),'--prewarm'],cwd=BASE,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);end=time.monotonic()+130
while time.monotonic()<end:
 hh=health(8101)
 if hh and hh.get('build')=='c3eae928077bc2b1'and not hh.get('load_errors'):break
 if p.poll()is not None:raise SystemExit('Rollback prewarm exited; J5 left live')
 time.sleep(.25)
else:p.terminate();raise SystemExit('Rollback prewarm timeout; J5 left live')
if before!=sha():p.terminate();raise SystemExit('Teaching changed while warming; retry rollback to include it. J5 left live.')
os.kill(pid,signal.SIGTERM);os.kill(p.pid,signal.SIGUSR1);end=time.monotonic()+9
while time.monotonic()<end:
 hh=health(8099)
 if hh and hh.get('build')=='c3eae928077bc2b1':break
 time.sleep(.05)
else:raise SystemExit('Rollback bind failed; inspect logs immediately; tunnel/watchdog untouched')
rec.update(rolled_back_at=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),rollback_pid=p.pid,rollback_health=200);(H/'ops/deployment.json').write_text(json.dumps(rec,indent=2));print('J4 understanding-only restored; health 200; PID',p.pid,'taught file',store)
