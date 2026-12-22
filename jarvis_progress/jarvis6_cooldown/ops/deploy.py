#!/usr/bin/env python3
"""Swap live J6 /raw worker to cooldown step 17681. Never touch ngrok. Auto-rollback to prior J6+14500."""
from common import *
from datetime import datetime
from zoneinfo import ZoneInfo
import urllib.parse
PREV=json.loads((OLD/'ops/deployment.json').read_text())
old=health(8099)
assert old and old['build']==PREV['build']==OLD_BUILD and old.get('wrapper')=='JARVIS-6-ownvoice'
assert old.get('j5_build')==J5_BUILD and not old.get('load_errors')
assert (old.get('own_voice') or {}).get('model')=='own-medium-319M-step14500'
oldpid=PREV['live_pid'];oldworker=PREV['worker_pid'];oldworkerport=PREV.get('worker_port',8106)
assert owns_port(oldpid,8099) and Path(f'/proc/{oldpid}/cwd').resolve()==OLD
assert owns_port(oldworker,oldworkerport) and Path(f'/proc/{oldworker}/cwd').resolve()==OLD
assert health(oldworkerport) and health(oldworkerport).get('sha256')=='d402d319ba7a33ee1d23f0fcd4e0293b0a139d8c111b872a97291845628e1cff'
assert sha(CKPT)==HASH
assert all(not port_open(p) for p in [8100,8101]),'prewarm web port busy'
preexisting=health(8107)
if preexisting:
 assert preexisting.get('ready') and preexisting.get('sha256')==HASH and preexisting.get('model')==MODEL,'8107 occupied by unexpected worker'
else:
 assert not port_open(8107),'8107 occupied by unexpected process'
os.environ['OWNVOICE_WORKER_PORT']='8107'
os.environ['OWNVOICE_OLD_WORKER_PORT']=str(oldworkerport)
rec={'status':'preparing','old_pid':oldpid,'old_worker_pid':oldworker,'old_worker_port':oldworkerport,'old_build':OLD_BUILD,'store':str(STORE),'source_sha256':sha(STORE),'swapped':False,'started_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'worker_port':8107,'checkpoint':str(CKPT),'checkpoint_sha256':HASH,'checkpoint_step':int(STEP)}
def save():(H/'ops/deployment.json').write_text(json.dumps(rec,indent=2))
frozen=freeze();(H/'ops/frozen_before.json').write_text(json.dumps(frozen,indent=2))
assert frozen_ok(frozen)
rec['baseline_checks']=all_checks(8099,'baseline');worker=candidate=rollback=None;save()
try:
 if preexisting:
  w=preexisting;worker=None;rec['worker_reused']=True
  # discover pid that owns 8107
  def pid_on_port(port):
    for n in Path('/proc').iterdir():
      if not n.name.isdigit():
        continue
      try:
        if owns_port(int(n.name),port):
          return int(n.name)
      except (PermissionError,OSError):
        continue
    raise RuntimeError('no pid owns port %s'%port)
  rec['worker_pid']=pid_on_port(8107);assert Path(f'/proc/{rec["worker_pid"]}/cwd').resolve()==H
  save()
 else:
  worker=launch('worker',8107);rec['worker_pid']=worker.pid;save();w=wait_health(8107,180,worker,model=MODEL)
 assert w['sha256']==HASH and w['model']==MODEL
 candidate=launch('candidate',8100);rec['live_pid']=candidate.pid;save();a=wait_health(8100,180,candidate)
 rec['build']=a['build'];assert a.get('j5_build')==J5_BUILD and a.get('wrapper')=='JARVIS-6-ownvoice'
 assert (a.get('own_voice') or {}).get('model')==MODEL and (a.get('own_voice') or {}).get('checkpoint_sha256')==HASH
 rec['predeploy_checks']=all_checks(8100,'predeploy')
 assert sha(STORE)==rec['source_sha256'],'new teaching during prewarm: abort and retry, no loss'
 rollback=launch('rollback',8101);rec['rollback_standby_pid']=rollback.pid;standby_sha=sha(STORE);save()
 rb=wait_health(8101,180,rollback,OLD_BUILD)
 assert (rb.get('own_voice') or {}).get('model')=='own-medium-319M-step14500'
 # Health-only (plus J5/J4) on standby: raw/voice would share the still-live 8106 worker with 8099.
 rec['rollback_standby_checks']={'j5':j5_checks(8101,'rollback_standby'),'j4':j4_checks(8101,'rollback_standby')}
 assert frozen_ok(frozen) and sha(STORE)==rec['source_sha256'],'frozen source/store changed; abort'
 start=time.perf_counter();stop_known(oldpid,OLD,8099)
 if sha(STORE)!=rec['source_sha256']:
  candidate.terminate();candidate.wait(timeout=10);rollback.terminate();rollback.wait(timeout=10)
  candidate=launch('candidate',8100);rec['live_pid']=candidate.pid;wait_health(8100,180,candidate,rec['build'])
  rollback=launch('rollback',8101);rec['rollback_standby_pid']=rollback.pid;wait_health(8101,180,rollback,OLD_BUILD);standby_sha=sha(STORE)
 os.kill(candidate.pid,signal.SIGUSR1);rec['swapped']=True;save();wait_health(8099,10,candidate,rec['build']);rec['swap_seconds']=time.perf_counter()-start;rec['swapped_et']=datetime.now(ZoneInfo('America/New_York')).isoformat();save()
 rec['postdeploy_checks']=all_checks(8099,'postdeploy')
 r=requests.get('https://borrowing-cackle-studio.ngrok-free.dev',allow_redirects=False,timeout=25);host=urllib.parse.urlparse(r.headers.get('Location','')).hostname
 assert r.status_code==302 and host=='idp.ngrok.com';assert frozen_ok(frozen)
 rec.update(status='live',health=200,ngrok_status=302,ngrok_redirect_host=host,frozen_unchanged=True,frozen_files=len(frozen),verified_et=datetime.now(ZoneInfo('America/New_York')).isoformat())
 rollback.terminate();rollback.wait(timeout=10);rec['rollback_standby_retired']=True
 if owns_port(oldworker,oldworkerport) and Path(f'/proc/{oldworker}/cwd').resolve()==OLD:os.kill(oldworker,signal.SIGTERM)
 rec['old_worker_retired']=True
 print('LIVE',json.dumps(rec),flush=True)
except BaseException as e:
 rec.update(status='failed',error=type(e).__name__+': '+str(e))
 if rec.get('swapped'):
  stop_known(candidate.pid,H,8099)
  if rollback is None or rollback.poll()is not None or sha(STORE)!=standby_sha:
   if rollback and rollback.poll()is None:rollback.terminate();rollback.wait(timeout=10)
   rollback=launch('rollback',8101);wait_health(8101,180,rollback,OLD_BUILD)
  os.kill(rollback.pid,signal.SIGUSR1);wait_health(8099,10,rollback,OLD_BUILD);rec.update(auto_rollback=True,status='rolled_back',rollback_pid=rollback.pid)
  if worker and worker.poll()is None:worker.terminate()
 else:
  if candidate and candidate.poll()is None:candidate.terminate()
  if rollback and rollback.poll()is None:rollback.terminate()
  if worker and worker.poll()is None:worker.terminate()
 raise
finally:save()
