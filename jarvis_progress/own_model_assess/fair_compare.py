import os,sys,json,time,math,gc,resource,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,'/workspace/jarvis_kaggle')
from model.transformer import JarvisTransformer,count_parameters
from model.bpe_tokenizer import BPETokenizer
O=Path('/workspace/jarvis/own_model_assess');torch.set_num_threads(4);torch.set_num_interop_threads(1)
corpus=[json.loads(l) for l in (O/'fair_corpus.jsonl').read_text().splitlines()]
tok=BPETokenizer.load('/workspace/jarvis_kaggle/bundle/tokenizer.json')
manifest=json.loads((O/'fair_corpus_manifest.json').read_text())
assert hashlib.file_digest((O/'fair_corpus.jsonl').open('rb'),'sha256').hexdigest()==manifest['corpus_sha256']
assert all(tok.decode(tok.encode(d['text'],add_eos=False))==d['text'] for d in corpus)
prompts=json.loads((O/'frozen_prompts.json').read_text())
models=[('base_14863','/workspace/jarvis/checkpoints/base_step_14863/step_14863.pt'),('medium_best_14500','/workspace/jarvis/checkpoints/medium_v3/best.pt'),('medium_latest_14681','/workspace/jarvis/checkpoints/medium_v3/step_14681/step_14681.pt')]
res={'evaluated_at':datetime.now(ZoneInfo('America/New_York')).isoformat(),'corpus_manifest':manifest,'method':{'context':512,'target_stride':256,'bos':1,'score_eos':False,'bits_per_byte':'sum natural-log token negative log likelihood / (ln(2) * original UTF-8 bytes), all text tokens scored once, exact roundtrip and no UNK','dtype':'float32','threads':4,'same_tokenizer':True,'tokenizer_path':'/workspace/jarvis_kaggle/bundle/tokenizer.json'},'models':{}}
for label,path in models:
 print('LOAD',label,flush=True);start=time.perf_counter()
 c=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
 meta=c['meta'];m=JarvisTransformer(vocab_size=meta['vocab_size'],attn=meta['attn'],**meta['arch']);load=m.load_state_dict(c['model'],strict=True);m.eval()
 row={'path':path,'bytes':Path(path).stat().st_size,'step':c['step'],'meta':meta,'params':count_parameters(m),'load_seconds':time.perf_counter()-start,'missing_keys':load.missing_keys,'unexpected_keys':load.unexpected_keys,'source_weight_dtype':str(next(iter(c['model'].values())).dtype),'resume':{},'documents':[]}
 # State loading is tested, but no backward pass, optimizer update or training is performed.
 if c.get('optimizer'):
  opt=torch.optim.AdamW(m.parameters(),lr=1e-4,betas=(.9,.95));opt.load_state_dict(c['optimizer']);bad_shapes=[];nonfinite=[]
  for pi,(p,s) in enumerate(opt.state.items()):
   for k in ['exp_avg','exp_avg_sq']:
    if tuple(s[k].shape)!=tuple(p.shape):bad_shapes.append([pi,k,list(s[k].shape),list(p.shape)])
    if not torch.isfinite(s[k]).all().item():nonfinite.append([pi,k])
  scaler=torch.amp.GradScaler('cpu');scaler.load_state_dict(c['scaler'])
  row['resume']={'optimizer_load_success':True,'optimizer_parameter_states':len(opt.state),'bad_shapes':bad_shapes,'nonfinite_moments':nonfinite,'adam_step_values':sorted(set(float(s['step']) for s in opt.state.values())),'lr':opt.param_groups[0]['lr'],'betas':opt.param_groups[0]['betas'],'weight_decay':opt.param_groups[0]['weight_decay'],'scaler_state_load_success_cpu_validation_only':True,'scaler':scaler.state_dict(),'scheduler_saved':any('sched' in k.lower() for k in c),'rng_saved':any(any(w in k.lower() for w in ['rng','random','sampler']) for k in c),'exact_stochastic_resume':False}
  del opt,scaler;gc.collect()
 print('RESUME',label,json.dumps(row['resume']),flush=True)
 with torch.inference_mode():
  start=time.perf_counter()
  for j,d in enumerate(corpus):
   ids=tok.encode(d['text'],add_eos=False);seq=[1]+ids;nll=0.0;n=0
   for st in range(0,len(ids),256):
    end=min(len(ids),st+256);left=max(0,end-512)
    x=torch.tensor([seq[left:end]],dtype=torch.long);y=torch.tensor([seq[left+1:end+1]],dtype=torch.long)
    if st>left:y[:,:st-left]=-100
    logits,_=m(x);ll=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-100,reduction='sum')
    nll+=float(ll);n+=end-st
   row['documents'].append({'id':d['id'],'nll':nll,'tokens':n,'utf8_bytes':d['utf8_bytes'],'bits_per_byte':nll/math.log(2)/d['utf8_bytes'],'nll_per_token':nll/n})
   if (j+1)%8==0:print('SCORED',label,j+1,flush=True)
  total=sum(d['nll'] for d in row['documents']);nt=sum(d['tokens'] for d in row['documents']);nb=sum(d['utf8_bytes'] for d in row['documents'])
  row['fair_score']={'nll_sum':total,'tokens':nt,'utf8_bytes':nb,'nll_per_token':total/nt,'perplexity':math.exp(total/nt),'bits_per_byte':total/math.log(2)/nb,'wall_seconds':time.perf_counter()-start}
  print('FAIR_SCORE',label,json.dumps(row['fair_score']),flush=True)
  if label=='base_14863':
   samples=[]
   with (O/'base_samples.txt').open('w') as f:
    f.write('97,700,352-parameter JARVIS base, step 14863. CPU FP32, 4 threads, no KV cache. Seed 20261109 reset for each completion.\n')
    for name,prompt in prompts['prompts']:
     x=torch.tensor([tok.encode(prompt,add_eos=False)])
     for temp in [.7,1.0]:
      torch.manual_seed(20261109);start=time.perf_counter();y=m.generate(x,max_new=48,temperature=temp,top_k=40,eos_id=1);elapsed=time.perf_counter()-start
      text=tok.decode(y[0,x.shape[1]:].tolist());n=y.shape[1]-x.shape[1]
      s={'id':name,'prompt':prompt,'temperature':temp,'seed':20261109,'output':text,'tokens':n,'seconds':elapsed,'tokens_per_second':n/elapsed};samples.append(s)
      f.write(f'\n=== {name} | T={temp} | {n} tokens | {elapsed:.3f}s | {n/elapsed:.3f} tokens/s ===\nPROMPT:\n{prompt}\nCONTINUATION (verbatim):\n{text}\n');f.flush()
      print('BASE_SAMPLE',name,temp,repr(text),flush=True)
    row['samples']=samples
    row['overall_tokens_per_second']=sum(s['tokens'] for s in samples)/sum(s['seconds'] for s in samples)
    raw=[]
    f.write('\nSUPPLEMENTARY RAW PROMPTS\n')
    for prompt in ['how are you','Hi, who are you?','What is the capital of France?']:
     for temp in [.7,1.0]:
      x=torch.tensor([tok.encode(prompt,add_eos=False)]);torch.manual_seed(20261109);start=time.perf_counter();y=m.generate(x,max_new=32,temperature=temp,top_k=40,eos_id=1);elapsed=time.perf_counter()-start
      text=tok.decode(y[0,x.shape[1]:].tolist());n=y.shape[1]-x.shape[1]
      s={'prompt':prompt,'temperature':temp,'output':text,'tokens':n,'seconds':elapsed,'tokens_per_second':n/elapsed};raw.append(s)
      f.write(f'\n=== RAW | T={temp} ===\nPROMPT:\n{prompt}\nCONTINUATION (verbatim):\n{text}\n');f.flush()
    row['raw_samples']=raw
   # Same context speed protocol as the first medium assessment.
   context=[];ids=tok.encode('User: I had a long day at school.\nJARVIS: What happened?\nUser: We studied history and practiced a play.\n',add_eos=False)
   for length in [32,128,384]:
    x=torch.tensor([(ids*((length//len(ids))+1))[:length]]);m(x);torch.manual_seed(20261109);start=time.perf_counter();m.generate(x,max_new=16,temperature=.7,top_k=40);elapsed=time.perf_counter()-start
    context.append({'input_tokens':length,'generated_tokens':16,'seconds':elapsed,'tokens_per_second':16/elapsed,'threads':4})
   row['context_speed']=context
 res['models'][label]=row;(O/'fair_comparison.json').write_text(json.dumps(res,indent=2))
 del m,c,row;gc.collect()
# Paired document bootstrap, not model reruns.
rng=np.random.default_rng(20261109);baseline=res['models']['base_14863'];comparisons=[]
for label in ['medium_best_14500','medium_latest_14681']:
 a=baseline['documents'];b=res['models'][label]['documents'];assert [x['id'] for x in a]==[x['id'] for x in b]
 differences=np.array([y['nll']-x['nll'] for x,y in zip(a,b)]);bytecounts=np.array([x['utf8_bytes'] for x in a]);idx=rng.integers(0,len(a),(10000,len(a)))
 boot=differences[idx].sum(axis=1)/math.log(2)/bytecounts[idx].sum(axis=1)
 comparisons.append({'comparison':label+' minus base_14863','bits_per_byte_delta':res['models'][label]['fair_score']['bits_per_byte']-baseline['fair_score']['bits_per_byte'],'paired_document_bootstrap_95_interval':np.quantile(boot,[.025,.975]).tolist(),'documents_medium_lower_nll':sum(y['nll']<x['nll'] for x,y in zip(a,b)),'n_documents':len(a),'warning':'Sampling uncertainty across these 32 human dialogues only; not a general-purpose intelligence or chat-quality guarantee.'})
res['comparisons']=comparisons;res['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
(O/'fair_comparison.json').write_text(json.dumps(res,indent=2));print('DONE',json.dumps(comparisons),flush=True)
