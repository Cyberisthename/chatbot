import sys,json,math,zipfile,hashlib,torch,numpy as np
from pathlib import Path
sys.path.insert(0,'/workspace/jarvis_kaggle')
from model.transformer import JarvisTransformer
O=Path('/workspace/jarvis/own_model_assess');torch.set_num_threads(2);torch.set_num_interop_threads(1)
checks=[]
for name in ['jarvis-data.zip','jarvis-data-medium.zip']:
 p=Path('/workspace/jarvis_kaggle')/name
 with zipfile.ZipFile(p) as z:
  b=z.read('tokenizer.json');checks.append({'archive':str(p),'tokenizer_sha256':hashlib.sha256(b).hexdigest()})
c=torch.load('/workspace/jarvis/checkpoints/base_step_14863/step_14863.pt',weights_only=True,map_location='cpu',mmap=True)
m=JarvisTransformer(vocab_size=c['meta']['vocab_size'],attn='plain',**c['meta']['arch']);m.load_state_dict(c['model']);m.eval()
a=np.load('/workspace/jarvis_kaggle/bundle/val_tokens.npy',mmap_mode='r');rng=np.random.default_rng(123);n=(len(a)-1)//512;losses=[]
with torch.inference_mode():
 for i in range(20):
  batch=[]
  for j in range(4):
   st=int(rng.integers(0,n))*512;batch.append(np.array(a[st:st+513],dtype=np.int64))
  x=torch.tensor(np.stack(batch)[:,:-1]);y=torch.tensor(np.stack(batch)[:,1:]);_,loss=m(x,y);losses.append(float(loss))
  if (i+1)%5==0:print('SCORED',i+1,flush=True)
r={'archive_tokenizer_checks':checks,'model_step':c['step'],'text_path':'/workspace/jarvis_kaggle/bundle/val_tokens.npy','method':'Kaggle trainer evaluation protocol: seed 123, 20 batches x 4 sequences x context 512, FP32 CPU; 40960 targets','nll_per_token':sum(losses)/len(losses),'perplexity':math.exp(sum(losses)/len(losses)),'batch_losses':losses,'note':'Legacy base validation reproduction, not the independent common dialogue test. A close match to historical loss supports the tokenizer/data association.'}
(O/'base_validation_reproduction.json').write_text(json.dumps(r,indent=2));print('DONE',json.dumps(r),flush=True)
