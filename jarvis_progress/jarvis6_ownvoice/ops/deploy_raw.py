#!/usr/bin/env python3
from common import *
from datetime import datetime
from zoneinfo import ZoneInfo
import urllib.parse
prev=json.loads((H/'ops/deployment.json').read_text());(H/'ops/deployment_guarded_initial.json').write_text(json.dumps(prev,indent=2))
old=health(8099);oldpid=prev['live_pid'];oldworker=prev['worker_pid'];oldworkerport=prev.get('worker_port',8105)
assert old and old['build']==prev['build'] and old.get('wrapper')=='JARVIS-6-ownvoice' and owns_port(oldpid,8099) and Path(f'/proc/{oldpid}/cwd').resolve()==H
assert all(not port_open(p)for p in [8100,8101,8106]),'prewarm port busy'
os.environ['OWNVOICE_WORKER_PORT']='8106'
rec={'status':'preparing_raw','old_pid':oldpid,'store':str(STORE),'source_store':str(STORE),'source_sha256':sha(STORE),'swapped':False,'started_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'worker_port':8106}
def save():(H/'ops/deployment.json').write_text(json.dumps(rec,indent=2))
def raw_checks(port,phase):
 path=H/f'logs/{phase}_raw.json'
 with path.open('w')as f:p=subprocess.run([PYTHON,str(H/'tests/raw_http.py'),f'http://127.0.0.1:{port}'],stdout=f,stderr=subprocess.STDOUT,timeout=100)
 assert p.returncode==0,f'raw smoke failed: {path}'
 d=json.loads(path.read_text());return {'checks':d['checks'],'max_wall_seconds':d['max_wall_seconds']}
frozen=json.loads((H/'ops/frozen_before.json').read_text());assert frozen_ok(frozen)
rec['baseline_checks']=checks(8099,'raw_baseline');worker=candidate=rollback=None;save()
try:
 worker=launch('worker',8106);rec['worker_pid']=worker.pid;save();wait_health(8106,120,worker)
 candidate=launch('candidate',8100);rec['live_pid']=candidate.pid;save();a=wait_health(8100,150,candidate);rec['build']=a['build'];assert a.get('j5_build')=='648aead50269f4e3'
 rec['predeploy_checks']=checks(8100,'raw_predeploy');rec['predeploy_voice']=voice_checks(8100,'raw_predeploy');rec['predeploy_raw']=raw_checks(8100,'raw_predeploy')
 assert sha(STORE)==rec['source_sha256'],'new teaching during prewarm: abort and retry, no loss'
 rollback=launch('rollback',8101);rec['rollback_standby_pid']=rollback.pid;standby_sha=sha(STORE);save();wait_health(8101,150,rollback,'648aead50269f4e3')
 assert frozen_ok(frozen) and sha(STORE)==rec['source_sha256'],'frozen source/store changed; abort'
 start=time.perf_counter();stop_known(oldpid,H,8099)
 # Re-load both engines if a committed fact arrived in the tiny final prewarm/stop interval.
 if sha(STORE)!=rec['source_sha256']:
  candidate.terminate();candidate.wait(timeout=10);rollback.terminate();rollback.wait(timeout=10)
  candidate=launch('candidate',8100);rec['live_pid']=candidate.pid;wait_health(8100,150,candidate,rec['build'])
  rollback=launch('rollback',8101);rec['rollback_standby_pid']=rollback.pid;wait_health(8101,150,rollback,'648aead50269f4e3');standby_sha=sha(STORE)
 os.kill(candidate.pid,signal.SIGUSR1);rec['swapped']=True;save();wait_health(8099,10,candidate,rec['build']);rec['swap_seconds']=time.perf_counter()-start;rec['swapped_et']=datetime.now(ZoneInfo('America/New_York')).isoformat();save()
 rec['postdeploy_checks']=checks(8099,'raw_postdeploy');rec['postdeploy_raw']=raw_checks(8099,'raw_postdeploy')
 r=requests.get('https://borrowing-cackle-studio.ngrok-free.dev',allow_redirects=False,timeout=25);host=urllib.parse.urlparse(r.headers.get('Location','')).hostname;assert r.status_code==302 and host=='idp.ngrok.com';assert frozen_ok(frozen)
 rec.update(status='live_raw',health=200,ngrok_status=302,ngrok_redirect_host=host,frozen_unchanged=True,frozen_files=len(frozen),verified_et=datetime.now(ZoneInfo('America/New_York')).isoformat())
 rollback.terminate();rollback.wait(timeout=10);rec['rollback_standby_retired']=True
 if owns_port(oldworker,oldworkerport) and Path(f'/proc/{oldworker}/cwd').resolve()==H:os.kill(oldworker,signal.SIGTERM)
 rec['old_worker_retired']=True
 print('RAW LIVE',json.dumps(rec),flush=True)
except BaseException as e:
 rec.update(status='failed',error=type(e).__name__+': '+str(e))
 if rec['swapped']:
  stop_known(candidate.pid,H,8099)
  if rollback is None or rollback.poll()is not None or sha(STORE)!=standby_sha:
   if rollback and rollback.poll()is None:rollback.terminate();rollback.wait(timeout=10)
   rollback=launch('rollback',8101);wait_health(8101,150,rollback,'648aead50269f4e3')
  os.kill(rollback.pid,signal.SIGUSR1);wait_health(8099,10,rollback,'648aead50269f4e3');rec.update(auto_rollback=True,status='rolled_back',rollback_pid=rollback.pid)
 else:
  if candidate and candidate.poll()is None:candidate.terminate()
  if rollback and rollback.poll()is None:rollback.terminate()
 if worker and worker.poll()is None:worker.terminate()
 raise
finally:save()
