import sys,json,time,torch
from pathlib import Path
sys.path.insert(0,'/workspace/jarvis_kaggle')
from model.transformer import JarvisTransformer
from model.bpe_tokenizer import BPETokenizer
O=Path('/workspace/jarvis/own_model_assess')
prompts=['how are you','Hi, who are you?','What is the capital of France?']
(O/'supplemental_raw_prompts.json').write_text(json.dumps({'prompts':prompts,'seed':20261109,'temperatures':[.7,1.0],'max_new_tokens':32},indent=2))
torch.set_num_threads(4);torch.set_num_interop_threads(1)
c=torch.load('/workspace/jarvis/checkpoints/medium_v3/best.pt',weights_only=True,map_location='cpu',mmap=True)
m=JarvisTransformer(vocab_size=c['meta']['vocab_size'],attn='plain',**c['meta']['arch']);m.load_state_dict(c['model']);m.eval()
t=BPETokenizer.load('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json');rows=[]
with torch.inference_mode(),(O/'samples.txt').open('a') as f:
 f.write('\n\nSUPPLEMENTAL RAW PROMPTS (no role tags; all outputs shown, not selected)\n')
 for p in prompts:
  x=torch.tensor([t.encode(p,add_eos=False)])
  for temp in [.7,1.0]:
   torch.manual_seed(20261109);start=time.perf_counter();y=m.generate(x,max_new=32,temperature=temp,top_k=40,eos_id=1);elapsed=time.perf_counter()-start
   text=t.decode(y[0,x.shape[1]:].tolist());n=y.shape[1]-x.shape[1]
   row={'prompt':p,'temperature':temp,'output':text,'tokens':n,'seconds':elapsed,'tokens_per_second':n/elapsed,'seed':20261109};rows.append(row)
   f.write(f'\n=== RAW | T={temp} | {n} tokens | {elapsed:.3f}s ===\nPROMPT:\n{p}\nCONTINUATION (verbatim):\n{text}\n');f.flush();print(json.dumps(row),flush=True)
(O/'supplemental_raw_results.json').write_text(json.dumps(rows,indent=2))
