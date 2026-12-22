#!/usr/bin/env python3
"""Manual rollback to frozen J4 understanding, preserving the latest taught file; never touches ngrok."""
import os,signal,json,time,subprocess,hashlib,datetime,zoneinfo
from pathlib import Path
import requests
H=Path(__file__).resolve().parent.parent;BASE=H.parent;rec=json.loads((H/'ops/deployment.json').read_text());pid=int(rec['live_pid']);store=Path(rec['store']);url='http://127.0.0.1:'
def sha():return hashlib.sha256(store.read_bytes() if store.exists() else b'').hexdigest()
def health(port):
 try:r=requests.get(url+str(port)+'/health',timeout=2);return r.json() if r.status_code==200 else None
 except requests.RequestException:return None
h=health(8099)
if h and h.get('build')=='c3eae928077bc2b1' and h.get('variant')=='understanding-only':print('Already on original J4 understanding-only; nothing to roll back.');raise SystemExit(0)
assert h and h.get('build')==rec['build'] and h.get('variant','').startswith('library-hookup-'),'Unexpected live build; refusing to stop anything'
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode();assert str(H/'web_server.py')in cmd,'PID no longer belongs to this library wrapper'
assert not health(8101),'8101 occupied; refusing to disrupt another server'
before=sha();env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',J4_PORT='8101',J4_LIBRARY='0',J4_OPINIONS='0',J4_STORE=str(store));f=(H/'logs/manual_rollback_server.log').open('ab');p=subprocess.Popen(['nice','-n','19','python3','-u',str(BASE/'web_server.py'),'--prewarm'],cwd=BASE,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
end=time.monotonic()+110
while time.monotonic()<end:
 hh=health(8101)
 if hh and hh.get('build')=='c3eae928077bc2b1' and not hh.get('load_errors'):break
 if p.poll()is not None:raise SystemExit('Rollback prewarm exited; library left live')
 time.sleep(.25)
else:p.terminate();raise SystemExit('Rollback prewarm timed out; library left live')
if before!=sha():p.terminate();raise SystemExit('Teaching changed while warming; retry rollback to include it. Nothing stopped.')
os.kill(pid,signal.SIGTERM);os.kill(p.pid,signal.SIGUSR1)
end=time.monotonic()+8
while time.monotonic()<end:
 hh=health(8099)
 if hh and hh.get('build')=='c3eae928077bc2b1':break
 time.sleep(.05)
else:raise SystemExit('Rollback rebind failed; inspect logs immediately (ngrok untouched)')
rec['rolled_back_at']=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat();rec['rollback_pid']=p.pid;(H/'ops/deployment.json').write_text(json.dumps(rec,indent=2));print('Rolled back to J4 understanding-only; health 200; PID',p.pid,'taught file preserved:',store)
