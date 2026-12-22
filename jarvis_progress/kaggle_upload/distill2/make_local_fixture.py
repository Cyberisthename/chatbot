"""LOCAL SMOKE ONLY: fake DISTILL-1 D8 checkpoint (depth-pruned merged SFT3, untrained) with the real blob format. Never uploaded."""
import json,hashlib
from pathlib import Path
nb=json.load(open('/workspace/jarvis/kaggle_upload/launch/jarvis_medium_human_sft_LAUNCH.ipynb'));g={'__name__':'fixture'}
for i in (1,3):exec(compile(''.join(nb['cells'][i]['source']),f'<c{i}>','exec'),g)
exec(compile(''.join(nb['cells'][4]['source']),'<c4>','exec'),g)
exec(compile(Path('lora_wrap.py').read_text(),'<lora>','exec'),g)
torch=g['torch'];torch.set_num_threads(2)
b=Path('local_fixture/input/sft3_output')
ck=torch.load(b/'sft800_base.pt',map_location='cpu',weights_only=True,mmap=True);sd={k:v.float() for k,v in ck['model'].items()};del ck
ad=torch.load(b/'adapter_best.pt',map_location='cpu',weights_only=False);A=ad['adapter'];sc=float(ad['lora']['scaling'])
for k in list(A):
  if k.endswith('lora_A'):st=k[:-7];sd[st+'.weight']=sd[st+'.weight']+sc*(A[st+'.lora_B'].float()@A[k].float())
L=[0,3,6,9,13,16,19,23];out={}
for k,v in sd.items():
  if k.startswith('blocks.'):
    o=int(k.split('.')[1])
    if o in L:out['blocks.'+str(L.index(o))+'.'+k.split('.',2)[2]]=v
  else:out[k]=v
arch={'d_model':1024,'n_layers':8,'n_heads':16,'d_ff':4096,'max_seq_len':512}
m=g['JarvisTransformer'](vocab_size=16000,attn='plain',gradient_checkpointing=False,**arch);m.load_state_dict(out,strict=True)
blob={'model':{k:v.detach().cpu().contiguous().clone() for k,v in m.state_dict().items()},'meta':{'arch':arch,'attn':'plain','vocab_size':16000,'tie_weights':True},'stage':'distill1','student':'D8','layer_map':L,'step':3500,
 'teacher':{'sft800_sha256':'7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623','sft3_adapter_sha256':'788cf98c15266958fbb8658a0e08a7aaade589814d8853d4a214688f8538f1e7'},
 'prereg_sha256':'8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb','tokenizer_sha256':'56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492','metrics':{'fixture':1.0}}
p=Path('local_fixture/input/distill1_output/student_D8_best.pt');torch.save(blob,p)
s=hashlib.sha256(p.read_bytes()).hexdigest();Path('local_fixture/FIXTURE_INIT.sha256').write_text(s+'  student_D8_best.pt (LOCAL FIXTURE, untrained)\n');print(s)
