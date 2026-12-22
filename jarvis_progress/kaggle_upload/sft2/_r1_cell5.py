EXPECTED_ARCH={'d_model':1024,'n_layers':24,'n_heads':16,'d_ff':4096,'max_seq_len':512}
EXPECTED_RESUME='ac37e296cd69afb18dea58b9f2678f3bf9a110f598283d62bf02705fa21bf918'
EXPECTED_TOK='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
OUTPUT.mkdir(parents=True,exist_ok=True)
summary={'status':'initializing','stage':'human_sft','training_enabled':RUN_TRAINING,'start_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'versions':{'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version()},'recipe':{'hours_total_budget':HOURS,'batch':BATCH,'accum':ACCUM,'context':CTX,'peak_lr':LR,'epochs_max':EPOCHS,'weight_decay':.01,'loss':'assistant targets + EOS only, token-weighted across accumulated batch','fresh_optimizer_intentional':True,'warmup_fraction':.03,'lr_schedule':'warmup + cosine to 1% floor','physical_cuda_devices_used':1},'auto_deploy':False}

def load_sft_batch(ids,masks,index,device):
 a=np.array(ids[index],dtype=np.int64);m=np.array(masks[index],dtype=np.bool_)
 x=torch.from_numpy(a[:,:-1].copy()).to(device)
 y=torch.from_numpy(np.where(m[:,1:],a[:,1:],-100).copy()).to(device)
 require(bool((y!=-100).any()),'batch has no assistant targets')
 return x,y

@torch.no_grad()
def assistant_eval(model,ids,masks,device,maximum=256):
 model.eval();nll=0.;nt=0
 for i in range(0,min(len(ids),maximum),BATCH):
  ix=np.arange(i,min(i+BATCH,len(ids),maximum));x,y=load_sft_batch(ids,masks,ix,device)
  with amp(device):logits,_=model(x)
  nll+=float(F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum'));nt+=int((y!=-100).sum())
 model.train();return {'assistant_val_ce':nll/nt,'assistant_val_ppl':math.exp(min(20,nll/nt)),'assistant_val_loss_tokens':nt,'assistant_val_examples':min(len(ids),maximum)}

def write_samples(model,tok,prompts,device):
 model.eval()
 with (OUTPUT/'samples.txt').open('w')as f:
  f.write('Evaluation only; NEVER reuse these machine continuations as human SFT data. Samples from latest.pt, not necessarily selected best.pt.\n')
  for name,prompt in prompts:
   for temp in [.7,1.0]:
    torch.manual_seed(20261109);x=torch.tensor([tok.encode(prompt).ids],device=device)
    with torch.inference_mode(),amp(device):y=model.generate(x,max_new=48,temperature=temp,top_k=40,eos_id=1)
    f.write(f'=== {name} T={temp} seed=20261109 ===\nPROMPT:\n{prompt}\nUNVERIFIED CONTINUATION:\n{tok.decode(y[0,x.shape[1]:].tolist())}\n\n')
  # Same serialization as SFT, in addition to the unchanged historical fixed prompts.
  for q in ['hi','how are you','I had a long day','What is your name?']:
   prompt='FACTS:\n\nUSER:\n'+q+'\nJARVIS:\n';torch.manual_seed(20261109);x=torch.tensor([tok.encode(prompt).ids],device=device)
   with torch.inference_mode(),amp(device):y=model.generate(x,max_new=48,temperature=.7,top_k=40,eos_id=1)
   f.write(f'=== SFT CONTRACT T=.7 ===\n{prompt}{tok.decode(y[0,x.shape[1]:].tolist())}\n\n')

def main():
 require(not RUN_TRAINING or not LOCAL_CPU_PREFLIGHT,'CPU mode is preflight-only')
 require(LOCAL_CPU_PREFLIGHT or torch.cuda.is_available(),'CUDA unavailable; never silently train on CPU')
 device=torch.device('cpu'if LOCAL_CPU_PREFLIGHT else'cuda:0');torch.set_num_threads(4)
 if device.type=='cuda':
  require('T4'in torch.cuda.get_device_name(0),'T4 recipe requires inspection on different hardware')
  summary['cuda_devices']=[torch.cuda.get_device_name(i)for i in range(torch.cuda.device_count())]
 # Do not guess which notebook/output model to fine-tune.
 candidates=[]
 for p in INPUT_ROOT.rglob('train_summary.json'):
  try:d=json.loads(p.read_text())
  except Exception:continue
  if d.get('stage')=='cpt_cooldown' and (d.get('status')=='complete' or LOCAL_CPU_PREFLIGHT and d.get('local_fixture')):candidates.append((p,d))
 require(len(candidates)==1,'attach exactly ONE completed stage-1 cooldown notebook output')
 cptpath,cpt=candidates[0];base=cptpath.parent;bestpath=base/'best.pt'
 require(cpt.get('inputs',{}).get('checkpoint_sha256')==EXPECTED_RESUME,'stage-1 lineage is not the owned checkpoint')
 require(bestpath.is_file() and sha(bestpath)==cpt['best_checkpoint_sha256'],'stage-1 best checkpoint hash mismatch')
 tokpath=base/'tokenizer.json';require(sha(tokpath)==EXPECTED_TOK,'wrong tokenizer')
 fairpath=base/'fair_corpus.jsonl';require(sha(fairpath)=='6119550b3841e4272912f4a664a1545e5396e1eb659de38abf8d67e1cda78e10','wrong fair corpus')
 require(sha(base/'frozen_prompts.json')=='851dd171e836a82d74930bf1348ae08a4797f729d8023cddca59997b3259c34a','fixed prompt set differs')
 prompts=json.loads((base/'frozen_prompts.json').read_text())['prompts']
 manifests=list(INPUT_ROOT.rglob('SFT_MANIFEST.json'));require(len(manifests)==1,'attach exactly one jarvis-human-sft dataset')
 mfpath=manifests[0];mf=json.loads(mfpath.read_text());data=mfpath.parent
 require(sha(mfpath)==EXPECTED_SFT_MANIFEST,'SFT dataset revision differs from reviewed package')
 require(mf['no_external_model_used'] and mf['persona_examples_included']==0,'unexpected persona/model-generated data')
 require(mf['tokenizer_sha256']==EXPECTED_TOK,'SFT tokenizer changed')
 for f in mf['files']:
   if f['file']=='examples.jsonl.gz' and not (data/'examples.jsonl.gz').exists():require(sha(data/'examples.jsonl')=='e83ca4fc147574bc57864c63707366587d217bd96f5e923a4f48eaa9c1a438d8','SFT input hash mismatch: examples.jsonl (unpacked)')
   else:require(sha(data/f['file'])==f['sha256'],'SFT input hash mismatch: '+f['file'])
 arrays={}
 for split in ['train','val','test']:
  ids=np.load(data/(split+'_ids.npy'),mmap_mode='r');m=np.load(data/(split+'_mask.npy'),mmap_mode='r')
  require(ids.dtype==np.uint16 and m.dtype==np.bool_ and ids.shape==m.shape and ids.shape==(mf['splits'][split]['examples'],513),'bad SFT array shape/dtype')
  require(int(ids.max())<16000 and not bool(m[:,0].any()) and bool((m[:,1:].sum(1)>0).all()),'bad IDs/assistant masks')
  require(bool((ids[:,0]==1).all()),'EOS/BOS boundary changed')
  arrays[split]=(ids,m)
 # Re-audit every retained target and its token mask against the human-text audit file.
 import gzip
 indexes={'train':0,'val':0,'test':0};audited=0
 with (gzip.open(data/'examples.jsonl.gz','rt') if (data/'examples.jsonl.gz').exists() else open(data/'examples.jsonl','rt'))as f:
  tok=Tokenizer.from_file(str(tokpath))
  for line in f:
   r=json.loads(line);require(r['human_target']is True,'nonhuman target record')
   src=r['source'];proof=r['provenance']
   require(src in ['oasst1','taskmaster1_self','dolly15k_grounded','squad2_grounded'],'unknown training source')
   if src=='oasst1':require(proof['synthetic']is False and not proof['model_name'] and proof['human_ancestor_ids'],'unverified OASST ancestry')
   if r['facts']:require(r['answer']in r['facts'],'grounding answer no longer retained verbatim in FACTS')
   split=r['split'];i=indexes[split];indexes[split]+=1;ids,m=arrays[split];target=ids[i][m[i]].tolist()
   require(target[-1]==1 and tok.decode(target[:-1])==r['answer'] and hashlib.sha256(r['answer'].encode()).hexdigest()==r['target_sha256'],'assistant labels do not match the human target')
   # User/history/facts must all be masked. Shifted y predicts the first answer at its boundary.
   prefix=[1]+tok.encode(r['prefix']).ids
   require(not bool(m[i,:len(prefix)].any()) and bool(m[i,len(prefix):len(prefix)+len(target)].all()),'prefix/assistant boundary mismatch')
   audited+=1
 require(all(indexes[k]==len(arrays[k][0])for k in indexes),'audit row counts differ')
 trainids,trainmask=arrays['train'];valids,valmask=arrays['val']
 data_hashes=cpt['inputs']['training_arrays_sha256']
 require(data_hashes['train_tokens.npy']['sha256']=='38da3650ebd1e99b08ffcedff3acdf64b8b6e23b7a08c7e7f0b9c44f28c49d1c' and data_hashes['val_tokens.npy']['sha256']=='3a3925d9e38633fc487adef36a808a99084bacbcf63556b1a1d2a07f1a2597bb','legacy validation lineage differs')
 trainpath=matching_input('train_tokens.npy',data_hashes['train_tokens.npy']['sha256'])
 valpath=matching_input('val_tokens.npy',data_hashes['val_tokens.npy']['sha256'])
 val=np.load(valpath,mmap_mode='r');require(val.shape==(3999745,)and val.dtype==np.uint16,'legacy val differs')
 corpus=[json.loads(l)for l in fairpath.read_text().splitlines()]
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 if device.type=='cuda':torch.cuda.manual_seed_all(SEED)
 ck=torch.load(bestpath,map_location='cpu',weights_only=True,mmap=True)
 require(ck['meta']['arch']==EXPECTED_ARCH and ck['meta']['attn']=='plain'and ck['meta']['vocab_size']==16000,'source model architecture mismatch')
 model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=True,**EXPECTED_ARCH).to(device);model.load_state_dict(ck['model'],strict=True)
 require(count_parameters(model)==319121408,'wrong parameter count')
 for p in model.parameters():require(torch.isfinite(p).all().item(),'nonfinite source model')
 meta=dict(ck['meta']);base_step=ck['step'];del ck;gc.collect()
 # Intentionally fresh optimizer for behavioral SFT; NOT a failed CPT resume.
 opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01);scaler=torch.amp.GradScaler(device.type)
 require(len(opt.state)==0,'fresh SFT optimizer must not inherit old Adam moments accidentally')
 baseline={**evaluate(model,val,tok,corpus,device),**assistant_eval(model,valids,valmask,device,maximum=32 if LOCAL_CPU_PREFLIGHT else 256)}
 require(abs(baseline['old_val_ce']-cpt['best_val_loss'])<.03,'stage-1 best old-val score not reproduced')
 summary.update(status='preflight_passed_no_training',source_cpt_summary=str(cptpath),source_base_step=base_step,source_base_sha256=sha(bestpath),source_best_val_loss=cpt['best_val_loss'],sft_manifest_sha256=EXPECTED_SFT_MANIFEST,audited_human_targets=audited,data=mf['splits'],baseline=baseline,licenses=[x['license']for x in mf['sources']],persona_status='none; waiting for genuinely human-authored lines',grounded_fraction_train=mf['splits']['train']['grounded_examples']/len(trainids),abstention_prose='not manufactured; unanswerable samples excluded')
 atomic_json(OUTPUT/'train_summary.json',summary);print('SFT PREFLIGHT PASSED',json.dumps(baseline),flush=True)
 if not RUN_TRAINING:return
 deadline=START_WALL+HOURS*3600-600;require(deadline-time.monotonic()>900,'insufficient remaining SFT budget')
 require(shutil.disk_usage(OUTPUT).free>10_000_000_000,'need >10GB free for atomic best/latest')
 shutil.copyfile(bestpath,OUTPUT/'best.pt')
 for name in ['tokenizer.json','fair_corpus.jsonl','frozen_prompts.json']:shutil.copyfile(base/name,OUTPUT/name)
 shutil.copyfile(mfpath,OUTPUT/'SFT_MANIFEST.json')
 rng=np.random.default_rng(SEED);order=rng.permutation(len(trainids));epoch=0;cursor=0;step=0;updates=0;input_tokens=0;loss_tokens=0
 total_steps=math.ceil(len(trainids)/(BATCH*ACCUM))*EPOCHS;warmup=max(1,int(total_steps*.03));best_loss=baseline['assistant_val_ce'];best_step=0;bad=0;best_is_sft=False;metrics=baseline
 start_train=time.monotonic();last_save=start_train;stop='time_budget'
 def save_best():
  tmp=OUTPUT/'best.pt.tmp'
  require(shutil.disk_usage(OUTPUT).free>850_000_000,'insufficient atomic best space')
  try:
   sd={k:(v.detach().cpu().half()if v.is_floating_point()else v.detach().cpu())for k,v in model.state_dict().items()}
   torch.save({'model':sd,'step':step,'base_step':base_step,'stage':'human_sft','meta':dict(meta,model_only=True,fp16=True),'metrics':metrics},tmp)
   chk=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True);require(chk['step']==step,'best save verification failed');del chk
   os.replace(tmp,OUTPUT/'best.pt');atomic_json(OUTPUT/'best.json',{'sft_step':step,'base_step':base_step,'assistant_val_ce':best_loss,'metrics':metrics,'sha256':sha(OUTPUT/'best.pt')})
  finally:
   if tmp.exists():tmp.unlink()
 def save_latest():
  require(shutil.disk_usage(OUTPUT).free>4_700_000_000,'insufficient atomic latest space; stop')
  tmp=OUTPUT/'latest.pt.tmp'
  try:
   payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'base_step':base_step,'meta':meta,'stage':'human_sft','scheduler':{'kind':'warmup_cosine','total_steps':total_steps,'warmup_steps':warmup,'last_step':step,'last_lr':opt.param_groups[0]['lr']},'rng':{'torch_cpu':torch.get_rng_state(),'torch_cuda_all':torch.cuda.get_rng_state_all(),'python':random.getstate(),'sampler':rng.bit_generator.state},'sampler':{'epoch':epoch,'cursor':cursor,'order':torch.tensor(order,dtype=torch.long)},'successful_updates':updates,'input_tokens_padded':input_tokens,'assistant_loss_tokens':loss_tokens,'pending_accumulation':0,'sft_manifest_sha256':EXPECTED_SFT_MANIFEST,'resolved_args':summary['recipe'],'best':{'assistant_val_ce':best_loss,'step':best_step,'is_sft':best_is_sft},'session_summary':dict(summary,status='checkpoint')}
   torch.save(payload,tmp)
   with tmp.open('rb')as f:os.fsync(f.fileno())
   import zipfile
   with zipfile.ZipFile(tmp)as z:require(z.testzip()is None,'latest ZIP CRC failed')
   chk=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True);require(chk['step']==step and chk['pending_accumulation']==0 and len(chk['optimizer']['state'])in[0,292],'latest structural check failed');del chk
   os.replace(tmp,OUTPUT/'latest.pt');(OUTPUT/'latest.txt').write_text('latest.pt\n');atomic_json(OUTPUT/'latest.json',{'sft_step':step,'sha256':sha(OUTPUT/'latest.pt'),'successful_updates':updates})
  finally:
   if tmp.exists():tmp.unlink()
 atomic_json(OUTPUT/'best.json',{'sft_step':0,'is_sft':False,'source':'unchanged stage-1 reference','assistant_val_ce':best_loss,'sha256':sha(OUTPUT/'best.pt')})
 save_latest();summary['status']='training'
 with (OUTPUT/'metrics.jsonl').open('a',buffering=1)as log:
  log.write(json.dumps({'step':0,'phase':'baseline',**baseline})+'\n')
  while epoch<EPOCHS and time.monotonic()<deadline:
   if cursor>=len(order):epoch+=1;cursor=0;order=rng.permutation(len(trainids))
   if epoch>=EPOCHS:stop='epochs_complete';break
   ix=order[cursor:min(cursor+BATCH*ACCUM,len(order))];cursor+=len(ix)
   denominator=int(trainmask[ix,1:].sum());require(denominator>0,'empty effective assistant batch')
   progress=min(1.,max((step+1)/total_steps,(time.monotonic()-start_train)/(deadline-start_train)))
   if step<warmup:lr_now=LR*(step+1)/warmup
   else:
    p=min(1.,max((step-warmup)/(max(1,total_steps-warmup)),progress));lr_now=LR*(.01+.99*.5*(1+math.cos(math.pi*p)))
   for g in opt.param_groups:g['lr']=lr_now
   opt.zero_grad(set_to_none=True);nll=0.
   for i in range(0,len(ix),BATCH):
    x,y=load_sft_batch(trainids,trainmask,ix[i:i+BATCH],device)
    with amp(device):logits,_=model(x)
    loss=F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum')
    require(torch.isfinite(loss).item(),'nonfinite assistant loss');nll+=float(loss.detach());scaler.scale(loss/denominator).backward()
   scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
   before=int(next(iter(opt.state.values()))['step'].item())if opt.state else 0
   scaler.step(opt);scaler.update();after=int(next(iter(opt.state.values()))['step'].item())if opt.state else 0
   updates+=after-before;step+=1;input_tokens+=len(ix)*512;loss_tokens+=denominator;opt.zero_grad(set_to_none=True)
   if step%25==0:
    row={'step':step,'epoch':epoch,'phase':'train','assistant_ce':nll/denominator,'lr':lr_now,'input_tokens_padded':input_tokens,'assistant_loss_tokens':loss_tokens,'tokens_per_sec':input_tokens/(time.monotonic()-start_train),'successful_updates':updates};log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
   if step%200==0 or cursor>=len(order):
    metrics={**evaluate(model,val,tok,corpus,device),**assistant_eval(model,valids,valmask,device)};log.write(json.dumps({'step':step,'phase':'eval',**metrics})+'\n')
    preserve=metrics['old_val_ce']<=baseline['old_val_ce']+.25 and metrics['fair_bpb']<=baseline['fair_bpb']*1.05
    if metrics['assistant_val_ce']<best_loss-1e-4 and preserve:best_loss=metrics['assistant_val_ce'];best_step=step;bad=0;best_is_sft=True;save_best()
    else:bad+=1
    if not preserve and (metrics['old_val_ce']>baseline['old_val_ce']+.5 or metrics['fair_bpb']>baseline['fair_bpb']*1.15):stop='base_preservation_gate';break
    if bad>=4:stop='early_stop_4_evaluations';break
   if time.monotonic()-last_save>=900:
    summary.update(end_step=step,best_step=best_step,best_assistant_val_ce=best_loss,latest_metrics=metrics,input_tokens_padded=input_tokens,assistant_loss_tokens=loss_tokens)
    save_latest();last_save=time.monotonic();atomic_json(OUTPUT/'train_summary.json',summary)
  metrics={**evaluate(model,val,tok,corpus,device),**assistant_eval(model,valids,valmask,device)}
  preserve=metrics['old_val_ce']<=baseline['old_val_ce']+.25 and metrics['fair_bpb']<=baseline['fair_bpb']*1.05
  if metrics['assistant_val_ce']<best_loss-1e-4 and preserve:best_loss=metrics['assistant_val_ce'];best_step=step;best_is_sft=True;save_best()
  test_metrics=assistant_eval(model,*arrays['test'],device,maximum=512)
  test_metrics={k.replace('assistant_val','assistant_test'):v for k,v in test_metrics.items()}
  summary.update(status='complete',stop_reason=stop,end_step=step,epochs_fully_completed=epoch,epoch_cursor=cursor,input_tokens_padded=input_tokens,assistant_loss_tokens=loss_tokens,successful_updates=updates,best_step=best_step,best_assistant_val_ce=best_loss,best_is_sft=best_is_sft,best_checkpoint_sha256=sha(OUTPUT/'best.pt'),last_metrics=metrics,held_out_assistant_test=test_metrics,latest_passes_base_preservation=preserve,samples_checkpoint='latest.pt',training_seconds=time.monotonic()-start_train,promotion='NOT authorized automatically; human review + live regression gates required')
  save_latest();write_samples(model,tok,prompts,device);log.write(json.dumps({'step':step,'phase':'final',**metrics,**test_metrics})+'\n')
try:
 main()
except BaseException as exc:
 summary.update(status='failed_closed',error=type(exc).__name__+': '+str(exc));traceback.print_exc();raise
finally:
 summary['end_et']=datetime.now(ZoneInfo('America/New_York')).isoformat();summary['total_wall_seconds']=time.monotonic()-START_WALL
 atomic_json(OUTPUT/'train_summary.json',summary);print('SUMMARY',json.dumps(summary,default=str),flush=True)
