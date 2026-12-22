#!/usr/bin/env python3
"""Deploy only a preregistered passing frozen J5 variant; prewarm and auto-rollback.
Never starts/stops/configures ngrok or /tmp/ngrok_watch2.sh.
"""
import os,sys,json,time,hashlib,signal,subprocess,datetime,zoneinfo,urllib.parse
from pathlib import Path
import requests
H=Path(__file__).resolve().parent.parent;BASE=H.parent/'jarvis4_world';OLDPID=79437;SOURCE=BASE/'store/taught_facts.jsonl';STORE=H/'store/live_taught_facts.jsonl';res=json.loads((H/'eval/runs/RESULTS.json').read_text());mode=res.get('selected');assert mode and res[mode]['gate']['passes'],'No variant passed: leave J4 live'
for r in json.loads((H/'hashes/engine_freeze.json').read_text())['files']:assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256'],r['path']
def sha(p):return hashlib.sha256(p.read_bytes()if p.exists()else b'').hexdigest()
def health(port):
 try:r=requests.get(f'http://127.0.0.1:{port}/health',timeout=2);return r.json()if r.status_code==200 else None
 except requests.RequestException:return None
old=health(8099);assert old and old.get('version')=='JARVIS-4' and old.get('build')=='c3eae928077bc2b1' and old.get('variant')=='understanding-only' and not old.get('load_errors'),'Live baseline changed; refusing to touch it'
assert Path(f'/proc/{OLDPID}/cwd').resolve()==BASE and b'web_server.py'in Path(f'/proc/{OLDPID}/cmdline').read_bytes(),'Unexpected old PID'
assert not health(8100) and not health(8101),'Prewarm ports occupied'
before=sha(SOURCE);STORE.write_bytes(SOURCE.read_bytes()if SOURCE.exists()else b'')
def launch(kind,port):
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 if kind=='candidate':script=H/'web_server.py';cwd=H;python=str(H/'.venv/bin/python');env.update(J5_PORT=str(port),J5_MODE=mode,J5_STORE=str(STORE))
 else:script=BASE/'web_server.py';cwd=BASE;python='python3';env.update(J4_PORT=str(port),J4_LIBRARY='0',J4_OPINIONS='0',J4_STORE=str(STORE))
 f=(H/f'logs/deploy_{kind}.log').open('ab');return subprocess.Popen(['nice','-n','19',python,'-u',str(script),'--prewarm'],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
candidate=launch('candidate',8100);rollback=launch('rollback',8101);rec={'mode':mode,'live_pid':candidate.pid,'rollback_standby_pid':rollback.pid,'old_pid':OLDPID,'store':str(STORE),'source_store':str(SOURCE),'source_sha256':before,'build':None,'swapped':False,'auto_rollback':False,'prewarm_at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat()}
def save(): (H/'ops/deployment.json').write_text(json.dumps(rec,indent=2))
save();print('PREWARM',mode,'candidate',candidate.pid,'rollback',rollback.pid,flush=True)
try:
 end=time.monotonic()+150
 while time.monotonic()<end:
  a,b=health(8100),health(8101)
  if a and b and not a.get('load_errors')and not b.get('load_errors'):break
  if candidate.poll()is not None or rollback.poll()is not None:raise RuntimeError('Prewarm process exited')
  time.sleep(.25)
 else:raise RuntimeError('Prewarm timeout')
 assert a['version']=='JARVIS-5'and a['variant']=='J5-context-'+mode and not a['opinions_enabled'];assert b['build']==old['build'];rec['build']=a['build']
 def checks(url,phase):
  total=0
  for name in ['regression_http','context_http']:
   f=(H/f'logs/{phase}_{name}.json').open('w');p=subprocess.run([str(H/'.venv/bin/python'),str(H/f'tests/{name}.py'),url],stdout=f,stderr=subprocess.STDOUT,timeout=120);f.close();assert p.returncode==0,f'{phase} {name} failed';d=json.loads((H/f'logs/{phase}_{name}.json').read_text());assert d['passed'];total+=d['checks']
  assert total==38;return total
 rec['predeploy_checks']=checks('http://127.0.0.1:8100','frozen_predeploy');assert before==sha(SOURCE),'New teaching arrived while prewarming; abort without swapping'
 start=time.perf_counter();os.kill(OLDPID,signal.SIGTERM);os.kill(candidate.pid,signal.SIGUSR1);rec.update(swapped=True,swapped_at=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat());save()
 end=time.monotonic()+9
 while time.monotonic()<end:
  live=health(8099)
  if live and live.get('version')=='JARVIS-5'and live.get('build')==rec['build']:break
  time.sleep(.025)
 else:raise RuntimeError('Postswap health failed')
 rec['swap_seconds']=time.perf_counter()-start;print('SWAPPED',rec['build'],rec['swap_seconds'],flush=True);rec['postdeploy_checks']=checks('http://127.0.0.1:8099','postdeploy')
 tunnel=requests.get('https://borrowing-cackle-studio.ngrok-free.dev',allow_redirects=False,timeout=25);host=urllib.parse.urlparse(tunnel.headers.get('Location','')).hostname;assert tunnel.status_code==302 and host=='idp.ngrok.com','OAuth redirect check failed';rec.update(ngrok_status=tunnel.status_code,ngrok_redirect_host=host,health=200,verified_at=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat());rollback.terminate();rec['rollback_standby_retired']=True;print('DEPLOY PASSED',rec['postdeploy_checks'],'ngrok',rec['ngrok_status'],host,flush=True)
except Exception as exc:
 rec['error']=str(exc)
 if rec['swapped']:
  candidate.terminate();os.kill(rollback.pid,signal.SIGUSR1);rec['auto_rollback']=True;end=time.monotonic()+9
  while time.monotonic()<end:
   live=health(8099)
   if live and live.get('build')==old['build']:rec['rollback_health']=200;break
   time.sleep(.05)
  rec['rollback_store_changed_during_checks']=sha(STORE)!=before;print('AUTO ROLLBACK',rec.get('rollback_health'),str(exc),flush=True)
 else:candidate.terminate();rollback.terminate();print('NO SWAP',str(exc),flush=True)
finally:save()
if rec.get('error'):raise SystemExit(1)
