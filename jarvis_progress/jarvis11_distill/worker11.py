#!/usr/bin/env python3
"""JARVIS-11 DISTILL-4 D12 staging worker.
Loads the frozen D12 student in fp32 and reuses worker9's generate/HTTP/KV/caps/LRU
without executing worker9's 24-layer SFT-800 load or its bf16 autocast.
Does not rewrite worker9.py. Staging ports only; never binds 8099/8107."""
import os,sys,json,time,threading,hashlib,re
from collections import OrderedDict
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
os.environ.update(OMP_NUM_THREADS=os.environ.get('J9_THREADS','4'),MKL_NUM_THREADS=os.environ.get('J9_THREADS','4'),OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
sys.path.insert(0,'/workspace/jarvis_kaggle')
import torch
import torch.nn.functional as F
from model.transformer import JarvisTransformer,count_parameters
from model.bpe_tokenizer import BPETokenizer

CKPT=Path(os.environ.get('J11_CKPT','/workspace/jarvis/kaggle_upload/distill4/results/student_D12_best.pt'))
HASH=os.environ.get('J11_HASH','8af566a777c403c79a1442ee191c64a20303b29188c47f781db7025b80069e5f')
STEP=int(os.environ.get('J11_STEP','7000'))
MODEL_NAME=os.environ.get('J11_MODEL','own-d12-168M-distill4')
EXPECTED_PARAMS=168015872
EXPECTED_PREREG='9547fadd455a4ff3dc4329223d88b281e5aa77fe91d05e4f49be39903100367d'
TOK=Path('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')
with CKPT.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH,'D12 SHA MISMATCH'
with TOK.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
NT=int(os.environ.get('J9_THREADS','4'));torch.set_num_threads(NT);torch.set_num_interop_threads(1)
c=torch.load(CKPT,map_location='cpu',mmap=True,weights_only=True)
assert c['step']==STEP and c['student']=='D12' and c['meta']['attn']=='plain'
assert c['meta']['arch']['d_model']==1024 and c['meta']['arch']['n_layers']==12
assert c['prereg_sha256']==EXPECTED_PREREG
M=JarvisTransformer(vocab_size=16000,attn='plain',**c['meta']['arch'])
M.load_state_dict({k:v.float() for k,v in c['model'].items()},strict=True);M.eval();del c
n=count_parameters(M,False);assert n==EXPECTED_PARAMS,n
assert M.lm_head.weight is M.tok_emb.weight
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
with torch.inference_mode(),torch.autocast('cpu',enabled=False):
 out,_=M(torch.tensor([[1,10,20]],dtype=torch.long));assert torch.isfinite(out).all().item()
 fwd(torch.tensor([[1]+[10]*100]),None)
print('READY '+MODEL_NAME+' fp32 params='+str(n),flush=True)

# Reuse frozen worker9 generate/HTTP, substituting only bf16 autocast -> fp32.
W9=Path('/workspace/jarvis/jarvis9_guard/worker9.py')
src=W9.read_text();i=src.index('def generate(b):');j=src.index("if __name__=='__main__':")
tail=src[i:j].replace("torch.autocast('cpu',dtype=torch.bfloat16)","torch.autocast('cpu',enabled=False)").replace("'dtype':'bf16'","'dtype':'fp32'")
exec(compile(tail,str(W9)+'__fp32_wrap','exec'),globals())

if __name__=='__main__':
 port=int(os.environ.get('J11_WORKER_PORT','8498'))
 assert port not in (8099,8107,8105,8106,8198,8199,8298,8299,8398,8399)
 Server(('127.0.0.1',port),H).serve_forever()
