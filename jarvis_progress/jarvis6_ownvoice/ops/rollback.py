#!/usr/bin/env python3
"""Safely restore frozen J5, preserving CURRENT taught facts; never touch ngrok."""
from common import *
from datetime import datetime
from zoneinfo import ZoneInfo
rec=json.loads((H/'ops/deployment.json').read_text());live=health(8099)
assert live and live.get('build')==rec['build'] and live.get('wrapper')=='JARVIS-6-ownvoice','not the recorded wrapper; refuse'
pid=rec['live_pid'];assert owns_port(pid,8099) and Path(f'/proc/{pid}/cwd').resolve()==H
assert not port_open(8101),'rollback prewarm port in use'
before=sha(STORE);p=launch('rollback',8101);a=wait_health(8101,150,p,'648aead50269f4e3')
try:
 assert sha(STORE)==before,'new teaching during rollback prewarm: abort and retry rather than lose facts'
 checks(8101,'rollback_predeploy')
 assert sha(STORE)==before,'new teaching during rollback checks: abort and retry'
 stop_known(pid,H,8099)
 if sha(STORE)!=before:
  p.terminate();p.wait(timeout=10);p=launch('rollback',8101);wait_health(8101,150,p,'648aead50269f4e3')
 os.kill(p.pid,signal.SIGUSR1);wait_health(8099,10,p,'648aead50269f4e3');checks(8099,'rollback_postdeploy')
 rec.update(status='manual_rollback',rollback_pid=p.pid,rollback_et=datetime.now(ZoneInfo('America/New_York')).isoformat(),rollback_store=str(STORE))
 (H/'ops/deployment.json').write_text(json.dumps(rec,indent=2))
 wpid=rec.get('worker_pid')
 if wpid and Path(f'/proc/{wpid}/cwd').exists() and Path(f'/proc/{wpid}/cwd').resolve()==H and owns_port(wpid,rec.get('worker_port',8105)):os.kill(wpid,signal.SIGTERM)
 print('Frozen J5 restored; current taught-fact store preserved; tunnel untouched.',flush=True)
except BaseException:
 if not rec.get('status')=='manual_rollback' and port_open(8101):p.terminate()
 raise
