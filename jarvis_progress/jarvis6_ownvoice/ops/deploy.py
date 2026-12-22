#!/usr/bin/env python3
"""Prewarm, unchanged38 + voice safety, narrowly targeted swap, automatic rollback.
Never starts/stops/modifies ngrok or its watcher. Authorised experimental wrapper only.
"""
from common import *
from datetime import datetime
from zoneinfo import ZoneInfo
import urllib.parse
OLDPID=103135;SOURCE=J5/'store/live_taught_facts.jsonl';rec={'status':'preparing','old_pid':OLDPID,'source_store':str(SOURCE),'store':str(STORE),'started_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'swapped':False}
def save():(H/'ops/deployment.json').write_text(json.dumps(rec,indent=2))
old=health(8099)
assert old and old.get('build')=='648aead50269f4e3' and old.get('version')=='JARVIS-5' and old.get('variant')=='J5-context-rules' and not old.get('load_errors'),'baseline changed: abort'
assert Path(f'/proc/{OLDPID}/cwd').resolve()==J5 and owns_port(OLDPID,8099),'old PID mismatch'
assert all(not port_open(p)for p in [8100,8101,8105]),'prewarm port occupied'
frozen=freeze();(H/'ops/frozen_before.json').write_text(json.dumps(frozen,indent=2));rec['source_sha256']=sha(SOURCE)
STORE.write_bytes(SOURCE.read_bytes()if SOURCE.exists()else b'')
rec['baseline_checks']=checks(8099,'baseline');worker=candidate=rollback=None
try:
 worker=launch('worker',8105);rec['worker_pid']=worker.pid;save()
 wait_health(8105,120,worker)
 candidate=launch('candidate',8100);rec['live_pid']=candidate.pid;save()
 a=wait_health(8100,150,candidate);rec['build']=a['build'];assert a.get('j5_build')==old['build'] and a['wrapper']=='JARVIS-6-ownvoice' and not a['opinions_enabled']
 rec['predeploy_checks']=checks(8100,'predeploy');rec['predeploy_voice']=voice_checks(8100,'predeploy')
 assert frozen_ok(frozen),'frozen source changed during preflight'
 assert sha(SOURCE)==rec['source_sha256'],'teaching arrived on old service: no swap, redo snapshot'
 rollback=launch('rollback',8101);rec['rollback_standby_pid']=rollback.pid;standby_sha=sha(STORE);save()
 wait_health(8101,150,rollback,old['build'])
 assert sha(SOURCE)==rec['source_sha256'],'teaching arrived while rollback prewarmed: abort'
 start=time.perf_counter();stop_known(OLDPID,J5,8099);os.kill(candidate.pid,signal.SIGUSR1);rec['swapped']=True;save()
 wait_health(8099,10,candidate,rec['build']);rec['swap_seconds']=time.perf_counter()-start;rec['swapped_et']=datetime.now(ZoneInfo('America/New_York')).isoformat();save()
 rec['postdeploy_checks']=checks(8099,'postdeploy');rec['postdeploy_voice']=voice_checks(8099,'postdeploy')
 tunnel=requests.get('https://borrowing-cackle-studio.ngrok-free.dev',allow_redirects=False,timeout=25)
 host=urllib.parse.urlparse(tunnel.headers.get('Location','')).hostname
 assert tunnel.status_code==302 and host=='idp.ngrok.com','ngrok OAuth redirect check failed'
 assert frozen_ok(frozen),'frozen source changed after swap'
 rec.update(status='live',health=200,ngrok_status=302,ngrok_redirect_host=host,frozen_unchanged=True,frozen_files=len(frozen),verified_et=datetime.now(ZoneInfo('America/New_York')).isoformat())
 rollback.terminate();rollback.wait(timeout=10);rec['rollback_standby_retired']=True
 print('DEPLOYED',json.dumps(rec),flush=True)
except BaseException as exc:
 rec.update(error=type(exc).__name__+': '+str(exc),status='failed')
 if rec['swapped']:
  # Re-prewarm from CURRENT persistent store if teaching occurred since standby load.
  if rollback is None or rollback.poll()is not None or sha(STORE)!=standby_sha:
   if rollback and rollback.poll()is None:rollback.terminate();rollback.wait(timeout=10)
   rollback=launch('rollback',8101);rec['rollback_standby_pid']=rollback.pid;wait_health(8101,150,rollback,old['build'])
  stop_known(candidate.pid,H,8099);os.kill(rollback.pid,signal.SIGUSR1)
  wait_health(8099,10,rollback,old['build']);rec.update(auto_rollback=True,rollback_health=200,status='rolled_back')
 else:
  if candidate and candidate.poll()is None:candidate.terminate()
  if rollback and rollback.poll()is None:rollback.terminate()
 if worker and worker.poll()is None:worker.terminate()
 print('DEPLOY FAILED',rec['error'],'rollback',rec.get('auto_rollback',False),flush=True)
 raise
finally:save()
