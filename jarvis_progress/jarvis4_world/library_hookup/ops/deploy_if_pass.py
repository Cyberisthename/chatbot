"""Gated reversible deployment. Only explicit known HTTP processes; ngrok is never signalled."""
import os,sys,json,time,hashlib,signal,subprocess,datetime,zoneinfo,urllib.parse
from pathlib import Path
import requests
H=Path(__file__).resolve().parent.parent;BASE=H.parent;OLDPID=79437;SOURCE=BASE/'store/taught_facts.jsonl';STORE=H/'store/live_taught_facts.jsonl';res=json.loads((H/'eval/runs/RESULTS.json').read_text());mode=res.get('selected');assert mode and res[mode]['gate']['passes'],'No preregistered configuration passed; leave library OFF'
for item in json.loads((H/'hashes/engine_freeze.json').read_text())['files']:assert hashlib.sha256((H/item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
def hashfile(p):return hashlib.sha256(p.read_bytes() if p.exists() else b'').hexdigest()
def health(port):
 try:r=requests.get(f'http://127.0.0.1:{port}/health',timeout=2);return r.json() if r.status_code==200 else None
 except requests.RequestException:return None
old=health(8099);assert old and old.get('build')=='c3eae928077bc2b1' and old.get('variant')=='understanding-only' and not old.get('load_errors'),'Live baseline changed; refusing swap'
assert Path(f'/proc/{OLDPID}/cwd').resolve()==BASE,'Old PID not in frozen J4 directory'
cmd=Path(f'/proc/{OLDPID}/cmdline').read_bytes();assert b'web_server.py'in cmd,'Unexpected old process'
assert not health(8100) and not health(8101),'Prewarm ports are occupied'
before=hashfile(SOURCE);STORE.write_bytes(SOURCE.read_bytes() if SOURCE.exists() else b'')
def launch(script,cwd,port,mode=None):
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',J4_PORT=str(port),J4_OPINIONS='0',J4_LIBRARY='0',J4_STORE=str(STORE));
 if mode:env['J4_HOOK_MODE']=mode
 f=(H/f'logs/deploy_{port}.log').open('ab');return subprocess.Popen(['nice','-n','19','python3','-u',str(script),'--prewarm'],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
candidate=launch(H/'web_server.py',H,8100,mode);rollback=launch(BASE/'web_server.py',BASE,8101);record={'mode':mode,'build':None,'live_pid':candidate.pid,'rollback_standby_pid':rollback.pid,'old_pid':OLDPID,'store':str(STORE),'source_store':str(SOURCE),'source_store_sha256':before,'prewarm_at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'swapped':False,'auto_rollback':False};(H/'ops/deployment.json').write_text(json.dumps(record,indent=2));print('PREWARM PIDs',candidate.pid,rollback.pid,flush=True)
try:
 end=time.monotonic()+150
 while time.monotonic()<end:
  a,b=health(8100),health(8101)
  if a and b and not a.get('load_errors') and not b.get('load_errors'):break
  if candidate.poll()is not None or rollback.poll()is not None:raise RuntimeError('Prewarm process exited')
  time.sleep(.25)
 else:raise RuntimeError('Prewarm timeout')
 assert a['variant']=='library-hookup-'+mode and not a['opinions_enabled'];assert b['build']==old['build'];record['build']=a['build']
 f=(H/'logs/frozen_predeploy_21.json').open('w');check=subprocess.run([sys.executable,str(BASE/'tests/regression_http.py'),'http://127.0.0.1:8100'],stdout=f,stderr=subprocess.STDOUT,timeout=120);f.close();assert check.returncode==0,'Frozen candidate HTTP regression failed; do not deploy'
 assert before==hashfile(SOURCE),'Teaching changed while warming; abort before swap'
 t0=time.perf_counter();os.kill(OLDPID,signal.SIGTERM);os.kill(candidate.pid,signal.SIGUSR1)
 record['swapped_at']=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat();record['swapped']=True
 end=time.monotonic()+9
 while time.monotonic()<end:
  live=health(8099)
  if live and live.get('build')==record['build']:break
  time.sleep(.025)
 else:raise RuntimeError('New live health check failed')
 record['swap_seconds']=(time.perf_counter()-t0);print('SWAPPED',record['build'],record['swap_seconds'],flush=True)
 f=(H/'logs/postdeploy_21.json').open('w');check=subprocess.run([sys.executable,str(BASE/'tests/regression_http.py'),'http://127.0.0.1:8099'],stdout=f,stderr=subprocess.STDOUT,timeout=120);f.close();assert check.returncode==0,'Postdeployment regression failed'
 record['postdeploy_http_checks']=json.loads((H/'logs/postdeploy_21.json').read_text())['checks'];assert record['postdeploy_http_checks']==21
 tunnel=requests.get('https://borrowing-cackle-studio.ngrok-free.dev',allow_redirects=False,timeout=25);record['ngrok_status']=tunnel.status_code;record['ngrok_redirect_host']=urllib.parse.urlparse(tunnel.headers.get('Location','')).hostname;assert tunnel.status_code==302 and record['ngrok_redirect_host']=='idp.ngrok.com','Tunnel OAuth redirect check failed'
 record['health']=200;record['verified_at']=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat();rollback.terminate();record['rollback_standby_retired']=True;print('DEPLOY PASSED',record['postdeploy_http_checks'],'ngrok',record['ngrok_status'],record['ngrok_redirect_host'],flush=True)
except Exception as exc:
 record['error']=str(exc)
 if record['swapped']:
  candidate.terminate();os.kill(rollback.pid,signal.SIGUSR1);record['auto_rollback']=True;end=time.monotonic()+9
  while time.monotonic()<end:
   live=health(8099)
   if live and live.get('build')==old['build']:record['rollback_health']=200;break
   time.sleep(.05)
  record['rollback_store_changed_since_prewarm']=hashfile(STORE)!=before
  print('AUTO ROLLBACK',record.get('rollback_health'),str(exc),flush=True)
 else:candidate.terminate();rollback.terminate();print('NO SWAP',str(exc),flush=True)
finally:(H/'ops/deployment.json').write_text(json.dumps(record,indent=2))
if record.get('error'):raise SystemExit(1)
