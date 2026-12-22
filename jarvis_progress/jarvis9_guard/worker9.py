#!/usr/bin/env python3
"""JARVIS-9 staging worker (loopback only). Same frozen SFT-800 weights/tokenizer and the same sampling rule as worker8
(temperature, top-k 40, prompt-hash seed, stop rules), plus: (1) KV cache over the unmodified weights (logits only for the
last position), (2) hard token caps (grounded 16), (3) exact-prompt LRU cache of COMPLETED drafts (cold at start)."""
import os,sys,json,time,threading,hashlib,re
from collections import OrderedDict
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
os.environ.update(OMP_NUM_THREADS=os.environ.get('J9_THREADS','4'),MKL_NUM_THREADS=os.environ.get('J9_THREADS','4'),OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
sys.path.insert(0,'/workspace/jarvis_kaggle')
import torch
import torch.nn.functional as F
from model.transformer import JarvisTransformer
from model.bpe_tokenizer import BPETokenizer
CKPT=Path(os.environ['J8_CKPT']);HASH=os.environ['J8_HASH'];STEP=int(os.environ['J8_STEP']);MODEL_NAME=os.environ['J8_MODEL']
TOK=Path('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')
with CKPT.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
with TOK.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
NT=int(os.environ.get('J9_THREADS','4'));torch.set_num_threads(NT);torch.set_num_interop_threads(1)
c=torch.load(CKPT,map_location='cpu',mmap=True,weights_only=True)
assert c['step']==STEP and c['meta']['attn']=='plain' and c['meta']['arch']['d_model']==1024 and c['meta']['arch']['n_layers']==24
M=JarvisTransformer(vocab_size=16000,attn='plain',**c['meta']['arch']);M.load_state_dict({k:v.float() for k,v in c['model'].items()},strict=True);M.eval();del c
T=BPETokenizer.load(str(TOK));BUSY=threading.Lock()
CACHE=OrderedDict();CACHE_MAX=512;STATS={'cache_hits':0,'cache_misses':0}
def fwd(ids,past):
 """KV-cached forward over the frozen modules; returns last-position logits and new cache."""
 B,Tn=ids.shape;p0=0 if past is None else past[0][0].shape[2]
 x=M.tok_emb(ids)+M.pos_emb(torch.arange(p0,p0+Tn))
 new=[]
 for i,b in enumerate(M.blocks):
  a=b.attn;h=b.ln1(x)
  q=a.q_proj(h).view(B,Tn,a.n_heads,a.head_dim).transpose(1,2)
  k=a.k_proj(h).view(B,Tn,a.n_heads,a.head_dim).transpose(1,2)
  v=a.v_proj(h).view(B,Tn,a.n_heads,a.head_dim).transpose(1,2)
  if past is not None:k=torch.cat([past[i][0],k],2);v=torch.cat([past[i][1],v],2)
  new.append((k,v))
  o=F.scaled_dot_product_attention(q,k,v,is_causal=past is None and Tn>1)
  x=x+a.o_proj(o.transpose(1,2).contiguous().view(B,Tn,a.d_model))
  x=x+b.mlp(b.ln2(x))
 return M.lm_head(M.ln_f(x[:,-1:,:]))[:,-1,:],new
with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
 out,_=M(torch.tensor([[1,10,20]],dtype=torch.long));assert torch.isfinite(out).all().item()
 fwd(torch.tensor([[1]+[10]*100]),None)  # warm kernels (no prompt content)
print('READY '+MODEL_NAME,flush=True)
def generate(b):
 start=time.perf_counter();mode=b.get('mode','guarded');raw=mode=='raw';grounded=mode=='grounded'
 budget=9.0 if raw else 3.2;secs=min(float(b.get('seconds',budget)),budget);deadline=start+secs
 prompt=str(b['prompt'])[:2400]
 cap=60 if raw else (16 if grounded else 40);max_new=min(int(b.get('max_new',cap)),cap)
 key=hashlib.sha256(json.dumps([mode,prompt,max_new]).encode()).hexdigest()
 if key in CACHE:
  CACHE.move_to_end(key);STATS['cache_hits']+=1;r=dict(CACHE[key]);r.update(seconds=time.perf_counter()-start,cache_hit=True,deadline_exceeded=False);return r
 STATS['cache_misses']+=1
 if grounded:ids=([1]+T.encode(prompt,add_eos=False))[-440:]
 else:ids=T.encode(prompt,add_eos=False)[-(256 if raw else 128):] or [1]
 new=[];stop='max_tokens'
 seed=int(hashlib.sha256(prompt.encode()).hexdigest()[:8],16);torch.manual_seed(seed)
 past=None;inp=torch.tensor([ids],dtype=torch.long)
 with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
  for _ in range(max_new):
   if time.perf_counter()>=deadline:stop='deadline';break
   logits,past=fwd(inp,past);scores=logits.float()/(.75 if raw else .65)
   scores[:,[0,2]]=float('-inf');v,_=torch.topk(scores,40);scores[scores<v[:,[-1]]]=float('-inf')
   nxt=int(torch.multinomial(torch.softmax(scores,dim=-1),1).item())
   if nxt==1:stop='eos';break
   new.append(nxt);inp=torch.tensor([[nxt]]);text=T.decode(new)
   if len(ids)+len(new)>=512:stop='context';break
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
 r={'text':text,'tokens':len(new),'input_tokens':len(ids),'seconds':elapsed,'stop':stop,'seed':seed,'dtype':'bf16','model':MODEL_NAME,'sha256':HASH,'deadline_exceeded':elapsed>secs+.1 or stop=='deadline','mode':mode,'cache_hit':False,'kv_cache':True}
 if stop in ('eos','newline','sentence','next_user','repetition') and not r['deadline_exceeded']:
  CACHE[key]={k:x for k,x in r.items() if k not in ('seconds',)};
  if len(CACHE)>CACHE_MAX:CACHE.popitem(last=False)
 return r
class H(BaseHTTPRequestHandler):
 def send(self,code,obj):
  s=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(s)));self.end_headers()
  try:self.wfile.write(s)
  except (BrokenPipeError,ConnectionResetError):pass
 def do_GET(self):
  if self.path!='/health':return self.send(404,{})
  self.send(200,{'ready':True,'model':MODEL_NAME,'sha256':HASH,'step':STEP,'busy':BUSY.locked(),'kv_cache':True,'threads':NT,**STATS,'cache_size':len(CACHE)})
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
if __name__=='__main__':
 port=int(os.environ['J8_WORKER_PORT']);assert port not in (8099,8107,8105,8106,8198,8199)
 Server(('127.0.0.1',port),H).serve_forever()
