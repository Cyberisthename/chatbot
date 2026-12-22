import os,json,time,signal,subprocess,hashlib,socket
from pathlib import Path
import requests
H=Path(__file__).resolve().parents[1]
OLD=H.parent/'jarvis6_ownvoice'
J5=H.parent/'jarvis5_context'
PYTHON=str(J5/'.venv/bin/python')
STORE=OLD/'store/live_taught_facts.jsonl'
CKPT=Path('/workspace/jarvis/checkpoints/medium_cooldown_17681/best.pt')
HASH='e04492bfb32322424c1baa8d854106c64dd187f6327f768fe40763454647aedf'
STEP='17681'
MODEL='own-medium-319M-step17681'
OLD_BUILD='1208a9a92d86bfe5'
J5_BUILD='648aead50269f4e3'
def sha(p):
 p=Path(p)
 if not p.exists():return hashlib.sha256(b'').hexdigest()
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def health(port):
 try:
  r=requests.get(f'http://127.0.0.1:{port}/health',timeout=.8);return r.json()if r.status_code==200 else None
 except (requests.RequestException,ValueError):return None
def port_open(port):
 with socket.socket() as s:s.settimeout(.15);return s.connect_ex(('127.0.0.1',port))==0
def owns_port(pid,port):
 inodes=set()
 for row in Path('/proc/net/tcp').read_text().splitlines()[1:]:
  x=row.split()
  if int(x[1].split(':')[1],16)==port and x[3]=='0A':inodes.add(x[9])
 for p in Path(f'/proc/{pid}/fd').iterdir():
  try:
   link=os.readlink(p)
   if link.startswith('socket:[')and link[8:-1]in inodes:return True
  except OSError:pass
 return False
def _log(kind,port):
 f=(H/f'logs/{kind}_{port}.log').open('ab');return f
def launch(kind,port,store=STORE):
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 if kind=='worker':
  script=H/'worker.py';cwd=H;python='/workspace/.venv_brain/bin/python'
  env.update(OWNVOICE_WORKER_PORT=str(port),OWNVOICE_DTYPE='bf16',OWNVOICE_CKPT=str(CKPT),OWNVOICE_HASH=HASH,OWNVOICE_STEP=STEP,OWNVOICE_MODEL=MODEL)
 elif kind=='candidate':
  script=H/'web_server.py';cwd=H;python=PYTHON
  env.update(J6_PORT=str(port),J6_STORE=str(store),OWNVOICE_WORKER_PORT=os.environ.get('OWNVOICE_WORKER_PORT','8107'),OWNVOICE_HASH=HASH,OWNVOICE_MODEL=MODEL)
 elif kind=='old_worker':
  script=OLD/'worker.py';cwd=OLD;python='/workspace/.venv_brain/bin/python'
  env.update(OWNVOICE_WORKER_PORT=str(port),OWNVOICE_DTYPE='bf16')
 elif kind=='rollback':
  script=OLD/'web_server.py';cwd=OLD;python=PYTHON
  env.update(J6_PORT=str(port),J6_STORE=str(store),OWNVOICE_WORKER_PORT=os.environ.get('OWNVOICE_OLD_WORKER_PORT','8106'))
 else:
  raise ValueError(kind)
 f=_log(kind,port)
 p=subprocess.Popen([python,'-u',str(script),'--prewarm'],cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);f.close();return p
def wait_health(port,seconds=180,p=None,build=None,model=None):
 end=time.monotonic()+seconds
 while time.monotonic()<end:
  a=health(port)
  if a and a.get('ready') and not a.get('load_errors') and (build is None or a.get('build')==build) and (model is None or a.get('model')==model or (a.get('own_voice') or {}).get('model')==model):
   return a
  if p is not None and p.poll()is not None:raise RuntimeError(f'process on {port} exited; see logs')
  time.sleep(.1)
 raise RuntimeError(f'health timeout on {port}')
def j5_checks(port,phase):
 total=0
 for name in ['regression_http','context_http']:
  path=H/f'logs/{phase}_{name}.json'
  with path.open('w')as f:p=subprocess.run([PYTHON,str(J5/f'tests/{name}.py'),f'http://127.0.0.1:{port}'],stdout=f,stderr=subprocess.STDOUT,timeout=120)
  assert p.returncode==0,f'{phase} {name} failed; see {path}'
  d=json.loads(path.read_text());assert d['passed'];total+=d['checks']
 assert total==38;return total
def j4_checks(port,phase):
 path=H/f'logs/{phase}_j4.json'
 script=H.parent/'jarvis7_better/ops/j4_behavior_http.py'
 with path.open('w')as f:p=subprocess.run([PYTHON,str(script),f'http://127.0.0.1:{port}'],stdout=f,stderr=subprocess.STDOUT,timeout=120)
 assert p.returncode==0,f'{phase} j4 failed; see {path}'
 d=json.loads(path.read_text());assert d['passed'] and d['checks']==21;return d['checks']
def raw_checks(port,phase):
 path=H/f'logs/{phase}_raw.json'
 with path.open('w')as f:p=subprocess.run([PYTHON,str(H/'tests/raw_http.py'),f'http://127.0.0.1:{port}'],stdout=f,stderr=subprocess.STDOUT,timeout=100)
 assert p.returncode==0,f'raw smoke failed: {path}'
 d=json.loads(path.read_text());assert d['passed'] and d['checks']==8;return {'checks':d['checks'],'max_wall_seconds':d['max_wall_seconds']}
def voice_checks(port,phase):
 path=H/f'logs/{phase}_voice.json'
 with path.open('w')as f:p=subprocess.run([PYTHON,str(H/'tests/voice_http.py'),f'http://127.0.0.1:{port}'],stdout=f,stderr=subprocess.STDOUT,timeout=180)
 assert p.returncode==0,f'voice smoke failed: {path}'
 d=json.loads(path.read_text());assert d['passed'] and d['checks']==22;return {k:d[k] for k in ['checks','own_attempts','own_accepted','max_wall_seconds']}
def all_checks(port,phase):
 return {'j5':j5_checks(port,phase),'j4':j4_checks(port,phase),'raw':raw_checks(port,phase),'voice':voice_checks(port,phase)}
def stop_known(pid,cwd,port):
 assert Path(f'/proc/{pid}/cwd').resolve()==Path(cwd) and owns_port(pid,port),'refusing unexpected process'
 os.kill(pid,signal.SIGTERM)
 end=time.monotonic()+8
 while port_open(port)and time.monotonic()<end:time.sleep(.025)
 assert not port_open(port),'listener did not stop; do not kill unrelated processes'
def freeze():
 roots=['jarvis5_context','jarvis4_world','jarvis3_smarter','jarvis1_integration']
 files=[]
 for name in roots:
  root=H.parent/name
  for p in sorted(root.rglob('*.py')):
   if any(x in p.relative_to(root).parts for x in ['.venv','logs','__pycache__']):continue
   files.append({'path':str(p),'sha256':sha(p)})
 for p in [J5/'models/context_intent.joblib',Path('/workspace/jarvis_kaggle/model/transformer.py'),Path('/workspace/jarvis_kaggle/model/attention.py'),Path('/workspace/jarvis_kaggle/model/bpe_tokenizer.py'),OLD/'web_server.py',OLD/'worker.py',OLD/'guard.py']:
  files.append({'path':str(p),'sha256':sha(p)})
 return files
def frozen_ok(files):return all(sha(Path(x['path']))==x['sha256'] for x in files)
