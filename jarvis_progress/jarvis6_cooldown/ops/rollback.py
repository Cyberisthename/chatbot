#!/usr/bin/env python3
"""Restore previous J6 wrapper + step14500 319M. Preserves current taught facts. Never touches ngrok."""
from common import *
from datetime import datetime
from zoneinfo import ZoneInfo
rec=json.loads((H/'ops/deployment.json').read_text());live=health(8099)
assert live and live.get('build')==rec['build'] and live.get('wrapper')=='JARVIS-6-ownvoice','not the recorded cooldown wrapper; refuse'
pid=rec['live_pid'];assert owns_port(pid,8099) and Path(f'/proc/{pid}/cwd').resolve()==H
assert all(not port_open(p) for p in [8101,8106] if p!=rec.get('old_worker_port')),'rollback prewarm port in use'
oldworkerport=rec.get('old_worker_port',8106)
os.environ['OWNVOICE_OLD_WORKER_PORT']=str(oldworkerport)
before=sha(STORE)
# Reuse still-running old worker if present; otherwise start it.
oldw=health(oldworkerport)
old_worker=None
if oldw and oldw.get('sha256')=='d402d319ba7a33ee1d23f0fcd4e0293b0a139d8c111b872a97291845628e1cff' and oldw.get('model')=='own-medium-319M-step14500':
 pass
else:
 assert not port_open(oldworkerport),'port %s occupied by unexpected process'%oldworkerport
 old_worker=launch('old_worker',oldworkerport);wait_health(oldworkerport,180,old_worker,model='own-medium-319M-step14500')
p=launch('rollback',8101);a=wait_health(8101,180,p,OLD_BUILD)
try:
 assert sha(STORE)==before,'new teaching during rollback prewarm: abort and retry rather than lose facts'
 all_checks(8101,'rollback_predeploy')
 assert sha(STORE)==before,'new teaching during rollback checks: abort and retry'
 stop_known(pid,H,8099)
 if sha(STORE)!=before:
  p.terminate();p.wait(timeout=10);p=launch('rollback',8101);wait_health(8101,180,p,OLD_BUILD)
 os.kill(p.pid,signal.SIGUSR1);wait_health(8099,10,p,OLD_BUILD);all_checks(8099,'rollback_postdeploy')
 rec.update(status='manual_rollback',rollback_pid=p.pid,rollback_et=datetime.now(ZoneInfo('America/New_York')).isoformat(),rollback_store=str(STORE),rollback_build=OLD_BUILD)
 (H/'ops/deployment.json').write_text(json.dumps(rec,indent=2))
 wpid=rec.get('worker_pid')
 if wpid and Path(f'/proc/{wpid}/cwd').exists() and Path(f'/proc/{wpid}/cwd').resolve()==H and owns_port(wpid,rec.get('worker_port',8107)):os.kill(wpid,signal.SIGTERM)
 print('Rolled back to J6 build %s + step14500 319M; taught-fact store preserved; tunnel untouched.'%OLD_BUILD,flush=True)
except BaseException:
 if not rec.get('status')=='manual_rollback' and port_open(8101):p.terminate()
 if old_worker and old_worker.poll() is None and rec.get('status')!='manual_rollback':
  # leave a newly started old worker if rollback completed; if not, do not kill a pre-existing one we didn't start
  pass
 raise
