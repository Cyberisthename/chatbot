import sys,os,json,hashlib,zipfile,shutil,torch
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
OUT=Path('/workspace/jarvis/own_model_assess')
items=[('base','/home/box/Downloads/step_14863.zip','/workspace/jarvis/checkpoints/base_step_14863/step_14863.pt'),('medium_latest','/home/box/Downloads/step_14681.zip','/workspace/jarvis/checkpoints/medium_v3/step_14681/step_14681.pt')]
rows=[]
for name,src,dst in items:
 s=Path(src);d=Path(dst);d.parent.mkdir(parents=True,exist_ok=True)
 row={'name':name,'download':str(s),'checkpoint':str(d),'verified_at':datetime.now(ZoneInfo('America/New_York')).isoformat()}
 if not s.exists():
  if not d.exists():raise FileNotFoundError(s)
  s=d
 row['bytes']=s.stat().st_size
 row['sha256']=hashlib.file_digest(s.open('rb'),'sha256').hexdigest()
 with zipfile.ZipFile(s) as z:
  row['zip_entries']=len(z.infolist());row['archive_root']=z.infolist()[0].filename.split('/')[0]
  bad=z.testzip()
  if bad:raise ValueError('CRC failed '+bad)
  row['all_archive_crcs_valid']=True
 if s!=d and not d.exists():
  try:os.link(s,d);row['transfer']='hardlink then verified unlink of original download'
  except OSError:shutil.copy2(s,d);row['transfer']='copy then verified unlink of original download'
 if hashlib.file_digest(d.open('rb'),'sha256').hexdigest()!=row['sha256']:raise ValueError('hash mismatch')
 c=torch.load(d,map_location='cpu',weights_only=True,mmap=True)
 row['top_level_keys']=list(c)
 row['step']=c.get('step');row['meta']=c.get('meta')
 row['tensor_model_keys']=len(c.get('model',{}))
 opt=c.get('optimizer',c.get('optimizer_state_dict'))
 row['optimizer_present']=bool(opt)
 if opt:
  state=opt.get('state',{});groups=opt.get('param_groups',[])
  row['optimizer_state_entries']=len(state)
  row['optimizer_param_groups']=[{k:v for k,v in g.items() if k!='params'}|{'n_parameter_ids':len(g.get('params',[]))} for g in groups]
  row['optimizer_state_fields']=sorted(set(k for v in state.values() for k in v))
  steps=[float(v['step']) for v in state.values() if 'step' in v]
  row['adam_step_range']=[min(steps),max(steps)] if steps else None
  row['optimizer_tensor_bytes']=sum(v.numel()*v.element_size() for x in state.values() for v in x.values() if torch.is_tensor(v))
 row['scaler_state']=c.get('scaler',c.get('grad_scaler'))
 row['scheduler_keys']=[k for k in c if 'sched' in k.lower()]
 row['rng_or_sampler_keys']=[k for k in c if any(x in k.lower() for x in ['rng','random','sampler'])]
 row['extra_top_level_types']={k:type(v).__name__ for k,v in c.items() if k not in ['model','optimizer','meta','scaler','step']}
 rows.append(row)
 (OUT/'downloaded_checkpoint_metadata.json').write_text(json.dumps(rows,indent=2,default=str))
 print(json.dumps(row,default=str),flush=True)
 del c
 if s!=d:
  s.unlink();row['original_zip_removed_after_verification']=True
 else:row['original_zip_removed_after_verification']=not Path(src).exists()
 (OUT/'downloaded_checkpoint_metadata.json').write_text(json.dumps(rows,indent=2,default=str))
print('DONE: native Torch ZIP files retained as .pt; no redundant extraction or re-zipping required.',flush=True)
