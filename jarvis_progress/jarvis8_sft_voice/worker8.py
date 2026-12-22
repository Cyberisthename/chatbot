#!/usr/bin/env python3
"""JARVIS-8 staging worker (loopback only). Same owned 319M architecture + 16k BPE; no network, no training.
Modes: raw / guarded (identical semantics to J6 worker) and grounded (SFT FACTS/USER/JARVIS format, BOS, stop at EOS/newline)."""
import os,sys,json,time,threading,hashlib,re
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
sys.path.insert(0,'/workspace/jarvis_kaggle')
import torch
from model.transformer import JarvisTransformer
from model.bpe_tokenizer import BPETokenizer
CKPT=Path(os.environ['J8_CKPT']);HASH=os.environ['J8_HASH'];STEP=int(os.environ['J8_STEP']);MODEL_NAME=os.environ['J8_MODEL']
TOK=Path('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')
with CKPT.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
with TOK.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
torch.set_num_threads(4);torch.set_num_interop_threads(1)
c=torch.load(CKPT,map_location='cpu',mmap=True,weights_only=True)
assert c['step']==STEP and c['meta']['attn']=='plain' and c['meta']['arch']['d_model']==1024 and c['meta']['arch']['n_layers']==24
M=JarvisTransformer(vocab_size=16000,attn='plain',**c['meta']['arch']);M.load_state_dict({k:v.float() for k,v in c['model'].items()},strict=True);M.eval();del c
T=BPETokenizer.load(str(TOK));BUSY=threading.Lock()
with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
 out,_=M(torch.tensor([[1,10,20]],dtype=torch.long));assert torch.isfinite(out).all().item()
print('READY '+MODEL_NAME,flush=True)
def generate(b):
 start=time.perf_counter();mode=b.get('mode','guarded');raw=mode=='raw';grounded=mode=='grounded'
 budget=9.0 if raw else 3.2;deadline=start+min(float(b.get('seconds',budget)),budget)
 prompt=str(b['prompt'])[:2400]
 if grounded:ids=([1]+T.encode(prompt,add_eos=False))[-440:]
 else:ids=T.encode(prompt,add_eos=False)[-(256 if raw else 128):] or [1]
 x=torch.tensor([ids],dtype=torch.long);new=[];stop='max_tokens'
 seed=int(hashlib.sha256(prompt.encode()).hexdigest()[:8],16);torch.manual_seed(seed)
 cap=60 if raw else 40
 with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
  for _ in range(min(int(b.get('max_new',cap)),cap)):
   if time.perf_counter()>=deadline:stop='deadline';break
   logits,_=M(x[:,-512:]);scores=logits[:,-1,:].float()/(.75 if raw else .65)
   scores[:,[0,2]]=float('-inf');v,_=torch.topk(scores,40);scores[scores<v[:,[-1]]]=float('-inf')
   nxt=int(torch.multinomial(torch.softmax(scores,dim=-1),1).item())
   if nxt==1:stop='eos';break
   new.append(nxt);x=torch.cat([x,torch.tensor([[nxt]])],dim=1);text=T.decode(new)
   if raw:
    if re.search(r'(?:^|\n)\s*User\s*:',text,re.I):stop='next_user';break
    if len(new)>=12:
     last=tuple(new[-4:]);count=sum(tuple(new[i:i+4])==last for i in range(len(new)-3))
     if count>=3:new=new[:-4];stop='repetition';break
   elif grounded:
    if '\n' in text:stop='newline';break
   else:
    if '\n' in text:stop='newline';break
    if len(new)>=2 and text.rstrip().endswith(('.','!','?')):stop='sentence';break
  text=T.decode(new).strip()
  if raw:text=re.split(r'(?:^|\n)\s*User\s*:',text,maxsplit=1,flags=re.I)[0].strip()
  else:text=text.split('\n',1)[0].strip()
 elapsed=time.perf_counter()-start
 return {'text':text,'tokens':len(new),'input_tokens':len(ids),'seconds':elapsed,'stop':stop,'seed':seed,'dtype':'bf16','model':MODEL_NAME,'sha256':HASH,'deadline_exceeded':elapsed>budget+.1 or stop=='deadline','mode':mode}
class H(BaseHTTPRequestHandler):
 def send(self,code,obj):
  s=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(s)));self.end_headers()
  try:self.wfile.write(s)
  except (BrokenPipeError,ConnectionResetError):pass
 def do_GET(self):
  if self.path!='/health':return self.send(404,{})
  self.send(200,{'ready':True,'model':MODEL_NAME,'sha256':HASH,'step':STEP,'busy':BUSY.locked()})
 def do_POST(self):
  if self.path!='/generate':return self.send(404,{})
  n=int(self.headers.get('Content-Length',0))
  if n>12000:return self.send(413,{})
  if not BUSY.acquire(blocking=False):return self.send(429,{'error':'busy'})
  try:self.send(200,generate(json.loads(self.rfile.read(n))))
  except Exception as e:self.send(500,{'error':type(e).__name__})
  finally:BUSY.release()
 def log_message(self,*a):pass
class Server(ThreadingHTTPServer):allow_reuse_address=True
port=int(os.environ['J8_WORKER_PORT']);assert port not in (8099,8107,8105,8106)
Server(('127.0.0.1',port),H).serve_forever()
