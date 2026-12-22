#!/usr/bin/env python3
"""JARVIS-10 worker: imports the frozen JARVIS-9 worker module UNCHANGED (loads SFT-800, KV cache, sampling, caps, LRU),
then applies the SFT3 LoRA adapter UNMERGED (kaggle_upload/sft3/lora_wrap.py) and serves worker9's handler on the J10 port."""
import os,sys,hashlib,importlib.util,json
from pathlib import Path
J=Path('/workspace/jarvis')
W9=J/'jarvis9_guard/worker9.py';LW=J/'kaggle_upload/sft3/lora_wrap.py'
ADP=Path(os.environ.get('J10_ADAPTER',str(J/'kaggle_upload/sft3/results/jarvis_human_sft3_output/adapter_best.pt')))
ADP_SHA='788cf98c15266958fbb8658a0e08a7aaade589814d8853d4a214688f8538f1e7'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(ADP)==ADP_SHA,'ADAPTER SHA MISMATCH'
os.environ.setdefault('J8_WORKER_PORT','0')
spec=importlib.util.spec_from_file_location('worker9',str(W9));w9=importlib.util.module_from_spec(spec);spec.loader.exec_module(w9)
spec=importlib.util.spec_from_file_location('lora_wrap',str(LW));lw=importlib.util.module_from_spec(spec);spec.loader.exec_module(lw)
import torch
probe=torch.tensor([[1]+list(range(300,340))])
with torch.inference_mode():base_logits=w9.M(probe)[0].float()
lw.apply_lora(w9.M,dropout=0.0)
a=torch.load(ADP,map_location='cpu',weights_only=True)
assert a['step']==915 and a['source_sha256']==w9.HASH,(a['step'],a['source_sha256'])
lw.load_adapter_state(w9.M,{k:v.float() for k,v in a['adapter'].items()});w9.M.eval()
n=sum(p.numel() for k,p in w9.M.named_parameters() if k.endswith(('lora_A','lora_B')));assert n==lw.EXPECTED_LORA_PARAMS,n
with torch.inference_mode():
 lw.set_lora_enabled(w9.M,False);off=w9.M(probe)[0].float()
 lw.set_lora_enabled(w9.M,True);on=w9.M(probe)[0].float()
assert torch.equal(off,base_logits),'adapter-off != SFT-800'
diff=(on-base_logits).abs().max().item();assert diff>1e-3,'adapter has no effect'
with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):w9.fwd(torch.tensor([[1]+[10]*100]),None)
FP=hashlib.sha256((w9.HASH+'+'+ADP_SHA).encode()).hexdigest()
w9.HASH=FP;w9.MODEL_NAME=os.environ.get('J10_MODEL','own-medium-319M-sft800+sft3-lora915');w9.CACHE.clear()
print(json.dumps({'checks':{'adapter_sha':ADP_SHA,'base_sha':'7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623','lora_params':n,'adapter_off_equals_base':True,'adapter_on_max_logit_diff':round(diff,4)},'fingerprint':FP}),flush=True)
print('READY '+w9.MODEL_NAME,flush=True)
if __name__=='__main__':
 port=int(os.environ['J10_WORKER_PORT']);allow_live=os.environ.get('J10_ALLOW_LIVE_PORT')=='1'
 assert port not in (8099,8105,8106,8198,8199,8298,8299) and (port!=8107 or allow_live)
 w9.Server(('127.0.0.1',port),w9.H).serve_forever()
