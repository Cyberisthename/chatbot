"""Read-only CPU assessment of existing own-model weights; no service changes/training."""
import os,sys,json,time,math,hashlib,platform,resource
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
sys.path.insert(0,'/workspace/jarvis_kaggle')
from model.transformer import JarvisTransformer,count_parameters
from model.bpe_tokenizer import BPETokenizer
OUT=Path('/workspace/jarvis/own_model_assess')
PROMPTS=[
 ('continuation_story','Once upon a time, a young student found a mysterious book.'),
 ('continuation_world','The Earth orbits the Sun, and the Moon'),
 ('chat_hi','User: hi\nJARVIS:'),
 ('chat_followup','User: hi\nJARVIS: Hey! How is your day going?\nUser: good you\nJARVIS:'),
 ('chat_how_are_you','User: how are you?\nJARVIS:'),
 ('fact','Question: What is the capital of France?\nAnswer:'),
 ('science','Question: What organ pumps blood around the human body?\nAnswer:'),
 ('emotion','User: im tired after school\nJARVIS:'),
 ('grounded_voice','Fact: Humans breathe oxygen.\nUser: What gas do humans breathe?\nJARVIS:'),
 ('math','User: whats 3+3\nJARVIS:'),
]
(OUT/'frozen_prompts.json').write_text(json.dumps({'seed':20261109,'temperatures':[0.7,1.0],'top_k':40,'max_new_tokens':48,'prompts':PROMPTS},indent=2))
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
path=Path('/workspace/jarvis/checkpoints/medium_v3/best.pt')
t0=time.perf_counter()
c=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
meta=c['meta']; arch=meta['arch']
model=JarvisTransformer(vocab_size=meta['vocab_size'],attn=meta['attn'],**arch)
load=model.load_state_dict(c['model'],strict=True); model.eval()
tok=BPETokenizer.load('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')
result={'assessed_at':datetime.now(ZoneInfo('America/New_York')).isoformat(), 'checkpoint':str(path),'bytes':path.stat().st_size,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'step':c['step'],'metadata':meta,'n_params':count_parameters(model),'model_dtype':str(next(model.parameters()).dtype),'tokenizer':str(Path('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')),'tokenizer_sha256':hashlib.file_digest(open('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json','rb'),'sha256').hexdigest(),'load_seconds':time.perf_counter()-t0,'torch':torch.__version__,'cpu':platform.processor(),'cpu_count':os.cpu_count(),'missing_keys':load.missing_keys,'unexpected_keys':load.unexpected_keys,'kv_cache':False,'samples':[]}
print('LOADED',json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
with torch.inference_mode():
 bench=[]
 ids=torch.tensor([tok.encode('User: hi\nJARVIS:',add_eos=False)])
 for n in [1,2,4]:
  torch.set_num_threads(n)
  model(ids)
  torch.manual_seed(20261109)
  start=time.perf_counter(); gen=model.generate(ids,max_new=8,temperature=.7,top_k=40)
  elapsed=time.perf_counter()-start
  row={'threads':n,'tokens':8,'seconds':elapsed,'tokens_per_second':8/elapsed};bench.append(row)
  print('THREAD_BENCH',json.dumps(row),flush=True)
 best=max(bench,key=lambda x:x['tokens_per_second'])['threads']
 torch.set_num_threads(best);result['thread_bench']=bench;result['threads']=best
 with (OUT/'samples.txt').open('w') as f:
  f.write('Existing own-model CPU assessment. Seed 20261109 reset before every generation; top-k 40; FP32; no KV cache.\n97.7M checkpoint not locally available; samples below are 319.1M only.\n')
  for i,(name,prompt) in enumerate(PROMPTS):
   ids=torch.tensor([tok.encode(prompt,add_eos=False)])
   for temp in [.7,1.0]:
    torch.manual_seed(20261109)
    start=time.perf_counter()
    gen=model.generate(ids,max_new=48,temperature=temp,top_k=40,eos_id=tok.eos_id)
    elapsed=time.perf_counter()-start
    continuation=tok.decode(gen[0,ids.shape[1]:].tolist())
    n=gen.shape[1]-ids.shape[1]
    row={'id':name,'prompt':prompt,'temperature':temp,'seed':20261109,'output':continuation,'generated_ids':gen[0,ids.shape[1]:].tolist(),'tokens':n,'seconds':elapsed,'tokens_per_second':n/elapsed}
    result['samples'].append(row)
    f.write(f'\n=== {name} | T={temp} | {n} tokens | {elapsed:.3f}s | {n/elapsed:.3f} tokens/s ===\nPROMPT:\n{prompt}\nCONTINUATION (verbatim):\n{continuation}\n');f.flush()
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    print('SAMPLE',name,temp,round(elapsed,2),repr(continuation),flush=True)
 # Deterministic contiguous prefix slices of existing validation arrays; no optimization.
 result['perplexity']=[]
 for bundle in ['bundle_medium','bundle']:
  p=Path('/workspace/jarvis_kaggle')/bundle/'val_tokens.npy'
  arr=np.load(p,mmap_mode='r'); losses=[]; start=time.perf_counter()
  for j in range(8):
   a=np.array(arr[j*256:j*256+257],dtype=np.int64)
   x=torch.tensor(a[:-1]).unsqueeze(0);y=torch.tensor(a[1:]).unsqueeze(0)
   logits,loss=model(x,y);losses.append(float(loss))
  mean=sum(losses)/len(losses)
  row={'path':str(p),'offset':0,'target_tokens':2048,'context':256,'windows':8,'mean_nll':mean,'perplexity':math.exp(mean),'seconds':time.perf_counter()-start,'warning':'Held out by bundle split, not independently audited for document-level overlap. Different bundles are different distributions.'}
  result['perplexity'].append(row); print('PPL',json.dumps(row),flush=True)
 result['max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 result['total_generation_tokens']=sum(x['tokens'] for x in result['samples'])
 result['total_generation_seconds']=sum(x['seconds'] for x in result['samples'])
 result['overall_tokens_per_second']=result['total_generation_tokens']/result['total_generation_seconds']
 (OUT/'results.json').write_text(json.dumps(result,indent=2))
 print('DONE',result['overall_tokens_per_second'],flush=True)
