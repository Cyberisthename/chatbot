#!/usr/bin/env python3
"""Outer server reuses frozen J6 raw/guarded controls without editing that source."""
import os,sys,importlib.util,hashlib,json,signal,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parent;BASE=Path('/workspace/jarvis/jarvis6_ownvoice');sys.path.insert(0,str(BASE))
os.environ['J6_STORE']=os.environ.get('J7_STORE',str(ROOT/'store/live_taught_facts.jsonl'))
os.environ['J6_PORT']=os.environ.get('J7_PORT','8100')
spec=importlib.util.spec_from_file_location('j6_frozen',BASE/'web_server.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from j7.core import Jarvis7
STAGE=int(os.environ.get('J7_STAGE','1'));DATA=Path(os.environ.get('J7_DATA',str(ROOT)))
base.J.__class__=Jarvis7;base.J.attach7(STAGE,DATA)
BUILD=hashlib.sha256(str(STAGE).encode()+b''.join(p.read_bytes() for p in [ROOT/'web_server.py',*sorted((ROOT/'j7').glob('*.py'))])).hexdigest()[:16]
base.BUILD=BUILD;base.PAGE=base.PAGE.replace('<title>JARVIS-5</title>','<title>JARVIS-7</title>').replace('<h2>JARVIS-5</h2>','<h2>JARVIS-7</h2><small>Frozen JARVIS-5 facts and JARVIS-6 own-model controls; J7 stage '+str(STAGE)+'</small>')
old_diagnostics=base.diagnostics
def diagnostics(t,st,voice,elapsed):
 d=old_diagnostics(t,st,voice,elapsed);d.update(wrapper='JARVIS-7',j7_stage=STAGE,opinion=getattr(t,'j7_opinion',None),library=getattr(t,'j7_library',None));return d
base.diagnostics=diagnostics
class Handler(base.H):
 def do_GET(self):
  if self.path=='/health':return self.send(200,{'version':'JARVIS-5','wrapper':'JARVIS-7','build':BUILD,'ready':True,'variant':'J7-stage-'+str(STAGE),**base.J.diag,'opinions_enabled':STAGE==1,'public_default_profanity':False,'j7_stage':STAGE})
  if self.path=='/sources':return self.send(200,(ROOT/'SOURCES.md').read_text(),'text/plain; charset=utf-8')
  return super().do_GET()
if __name__=='__main__':
 port=int(os.environ.get('J7_PORT','8099'));base.PORT=port
 while True:
  server=base.Server(('127.0.0.1',port),Handler);t=threading.Thread(target=server.serve_forever,daemon=True);t.start();print('READY J7',STAGE,BUILD,port,flush=True)
  base.SWITCH.wait();base.SWITCH.clear();server.shutdown();server.server_close();t.join();port=8099
