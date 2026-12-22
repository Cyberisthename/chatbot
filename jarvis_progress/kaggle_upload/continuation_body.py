EXPECTED_ARCH={'d_model':1024,'n_layers':24,'n_heads':16,'d_ff':4096,'max_seq_len':512}
EXPECTED_RESUME='ac37e296cd69afb18dea58b9f2678f3bf9a110f598283d62bf02705fa21bf918'
EXPECTED_BEST='d402d319ba7a33ee1d23f0fcd4e0293b0a139d8c111b872a97291845628e1cff'
EXPECTED_TOK='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
EXPECTED_CORPUS='6119550b3841e4272912f4a664a1545e5396e1eb659de38abf8d67e1cda78e10'
OUTPUT.mkdir(parents=True,exist_ok=True)
summary={'status':'initializing','stage':'cpt_cooldown','training_enabled':RUN_TRAINING,'start_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'source_step':14681,'bit_exact_legacy_resume':False,'legacy_missing':['RNG','sampler','pending accumulation','resolved args'],'versions':{'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version()},'recipe':{'hours_total_budget':HOURS,'batch':BATCH,'accum':ACCUM,'context':CTX,'lr':LR,'lr_policy':'stable then cosine cooldown to 1% peak; deliberate new stage schedule','eval_every':EVAL_EVERY,'patience':PATIENCE,'uses_cuda_devices':1,'gradient_checkpointing':True,'additional_steps_cap':CPT_EXTRA_STEPS,'decay_start_fraction':CPT_DECAY_START,'lr_floor_fraction':LR_FLOOR}}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,message):
 if not ok:raise RuntimeError('FAIL CLOSED: '+message)
def atomic_json(p,obj):
 p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));os.replace(tmp,p)
def matching_input(filename,digest):
 paths=sorted(INPUT_ROOT.rglob(filename))
 matches=[p for p in paths if p.is_file() and sha(p)==digest]
 require(len(matches)>0,f'No hash-verified input {filename}; attach the correct private datasets')
 return matches[0]
def validate_optimizer(model,opt):
 require(len(opt.param_groups)==1,'unexpected optimizer parameter groups')
 g=opt.param_groups[0]
 require(abs(g['lr']-LR)<1e-12 and tuple(g['betas'])==(.9,.95) and abs(g['weight_decay']-.1)<1e-12,'optimizer recipe differs')
 require(len(opt.state)==292 and len(list(model.parameters()))==292,'all 292 Adam parameter states required')
 steps=set()
 for p in model.parameters():
  s=opt.state[p]
  require(set(['exp_avg','exp_avg_sq','step']).issubset(s),'incomplete Adam state')
  steps.add(int(s['step'].item()))
  for k in ['exp_avg','exp_avg_sq']:
   require(s[k].shape==p.shape and torch.isfinite(s[k]).all().item(),'bad optimizer moment shape/nonfinite')
  require((s['exp_avg_sq']>=0).all().item(),'negative second moment')
 require(steps=={14679},f'expected Adam counter 14679, not {steps}; do not repair AMP skips')
 return 14679

def get_batch(arr,batch,rng,device):
 # Exactly the historical aligned 512-token sampling procedure.
 n=(len(arr)-1)//CTX
 ix=rng.integers(0,n,size=batch)
 chunks=np.stack([np.array(arr[int(i)*CTX:int(i)*CTX+CTX+1],dtype=np.int64) for i in ix])
 return torch.from_numpy(chunks[:,:-1].copy()).to(device),torch.from_numpy(chunks[:,1:].copy()).to(device)

def amp(device):return torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda')
@torch.no_grad()
def evaluate(model,val,tok,corpus,device):
 model.eval();rng=np.random.default_rng(123);losses=[]
 for _ in range(20):
  x,y=get_batch(val,min(4,BATCH),rng,device)
  with amp(device):_,loss=model(x,y)
  losses.append(float(loss))
 old=float(np.mean(losses));nll=0.;nt=0;nb=0
 # Identical owned-tokenizer, EOS-start-only, stride256/context512 evaluation.
 for doc in corpus:
  ids=tok.encode(doc['text']).ids
  require(tok.decode(ids)==doc['text'] and 2 not in ids,'lossy fair-corpus tokenization')
  seq=[1]+ids
  for st in range(0,len(ids),256):
   end=min(len(ids),st+256);left=max(0,end-CTX)
   x=torch.tensor([seq[left:end]],dtype=torch.long,device=device)
   y=torch.tensor([seq[left+1:end+1]],dtype=torch.long,device=device)
   if st>left:y[:,:st-left]=-100
   with amp(device):logits,_=model(x)
   nll+=float(F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum'))
   nt+=end-st
  nb+=len(doc['text'].encode('utf-8'))
 model.train();result={'old_val_ce':old,'old_val_ppl':math.exp(old),'fair_bpb':nll/math.log(2)/nb,'fair_nll_per_token':nll/nt,'fair_tokens':nt,'fair_utf8_bytes':nb}
 require(all(math.isfinite(result[k]) for k in ['old_val_ce','fair_bpb','fair_nll_per_token']),'nonfinite evaluation')
 return result

def main():
 require(not RUN_TRAINING or not LOCAL_CPU_PREFLIGHT,'CPU mode is validation-only')
 require(LOCAL_CPU_PREFLIGHT or torch.cuda.is_available(),'CUDA unavailable; no training fallback')
 device=torch.device('cpu' if LOCAL_CPU_PREFLIGHT else 'cuda:0')
 torch.set_num_threads(4)
 if device.type=='cuda':
  summary['cuda']={'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],'selected':str(device),'total_memory':torch.cuda.get_device_properties(0).total_memory}
  require('T4' in torch.cuda.get_device_name(0),'this recipe was specified for T4; inspect changed hardware before proceeding')
 resume=matching_input('step_14681.pt',EXPECTED_RESUME)
 best_input=matching_input('best.pt',EXPECTED_BEST)
 tokpath=matching_input('tokenizer.json',EXPECTED_TOK)
 fairpath=matching_input('fair_corpus.jsonl',EXPECTED_CORPUS)
 prompt_path=matching_input('frozen_prompts.json','851dd171e836a82d74930bf1348ae08a4797f729d8023cddca59997b3259c34a')
 require(len(json.loads(prompt_path.read_text())['prompts'])==10,'fixed prompt set differs')
 manifests=list(INPUT_ROOT.rglob('MANIFEST.json'))
 manifests=[p for p in manifests if json.loads(p.read_text()).get('name')=='jarvis-medium-resume']
 require(len(manifests)==1,'exactly one resume MANIFEST.json required')
 manifest=json.loads(manifests[0].read_text())
 require(manifest['existing_data']['train_tokens.npy']['sha256']=='38da3650ebd1e99b08ffcedff3acdf64b8b6e23b7a08c7e7f0b9c44f28c49d1c' and manifest['existing_data']['val_tokens.npy']['sha256']=='3a3925d9e38633fc487adef36a808a99084bacbcf63556b1a1d2a07f1a2597bb','legacy data manifest hashes changed')
 trainpath=matching_input('train_tokens.npy',manifest['existing_data']['train_tokens.npy']['sha256'])
 valpath=matching_input('val_tokens.npy',manifest['existing_data']['val_tokens.npy']['sha256'])
 train=np.load(trainpath,mmap_mode='r');val=np.load(valpath,mmap_mode='r')
 require(train.dtype==np.uint16 and val.dtype==np.uint16 and train.shape==(195999745,) and val.shape==(3999745,),'medium token arrays differ')
 # Full streaming vocabulary-bound checks, not just a random spot check.
 for arr in [train,val]:
  for i in range(0,len(arr),1000000):require(int(arr[i:i+1000000].max())<16000,'token ID outside own vocabulary')
 tok=Tokenizer.from_file(str(tokpath));require(tok.get_vocab_size()==16000,'vocabulary size mismatch')
 corpus=[json.loads(l) for l in fairpath.read_text().splitlines()]
 require(len(corpus)==32 and sum(len(d['text'].encode('utf-8')) for d in corpus)==30680,'evaluation corpus changed')
 summary['inputs']={'checkpoint':str(resume),'checkpoint_sha256':EXPECTED_RESUME,'tokenizer':str(tokpath),'tokenizer_sha256':EXPECTED_TOK,'train':str(trainpath),'val':str(valpath),'train_tokens':len(train),'val_tokens':len(val),'fair_sha256':EXPECTED_CORPUS,'training_arrays_sha256':manifest['existing_data']}
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 if device.type=='cuda':torch.cuda.manual_seed_all(SEED)
 checkpoint=torch.load(resume,map_location='cpu',weights_only=True,mmap=True)
 require(checkpoint['step']==14681 and checkpoint['meta']['arch']==EXPECTED_ARCH and checkpoint['meta']['attn']=='plain' and checkpoint['meta']['vocab_size']==16000,'resume step/architecture mismatch')
 require(checkpoint.get('optimizer') and checkpoint.get('scaler'),'full optimizer + AMP state required; best.pt is NOT a resume checkpoint')
 model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=True,**EXPECTED_ARCH).to(device)
 model.load_state_dict(checkpoint['model'],strict=True)
 require(count_parameters(model)==319121408,'parameter count mismatch')
 for p in model.parameters():require(torch.isfinite(p).all().item(),'nonfinite weights')
 opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=.1)
 opt.load_state_dict(checkpoint['optimizer']);updates=validate_optimizer(model,opt)
 scaler=torch.amp.GradScaler(device.type);scaler.load_state_dict(checkpoint['scaler'])
 require(scaler.state_dict()==checkpoint['scaler'],'AMP scaler state not faithfully restored')
 # Old file has no RNG state; explicitly start and document a new continuation sampler.
 rng=np.random.default_rng(SEED+checkpoint['step']);step=int(checkpoint['step']);meta=dict(checkpoint['meta'])
 best_loss=3.2063471913337707;best_step=14500;bad_evals=0
 summary.update(status='preflight',optimizer_parameter_states=len(opt.state),adam_counter=updates,global_step=step,scaler=scaler.state_dict(),sampler_seed=SEED+step,resume_exact=False)
 del checkpoint;gc.collect()
 first=evaluate(model,val,tok,corpus,device);summary['preflight_metrics']=first
 require(abs(first['old_val_ce']-3.2095414638519286)<.02,'old validation does not reproduce within AMP tolerance')
 require(abs(first['fair_bpb']-1.663223)<.05,'common-text score does not reproduce within AMP tolerance')
 atomic_json(OUTPUT/'train_summary.json',summary);print('PREFLIGHT PASSED',json.dumps(first),flush=True)
 if not RUN_TRAINING:
  summary['status']='preflight_passed_no_training';return
 # Leave at least 10 min of an 8h notebook session for final validation / save.
 deadline=START_WALL+HOURS*3600-600
 require(deadline-time.monotonic()>900,'preflight consumed too much of the total runtime budget')
 require(shutil.disk_usage(OUTPUT).free>10_000_000_000,'need >10GB free for best+latest atomic rotation')
 shutil.copyfile(best_input,OUTPUT/'best.pt')
 atomic_json(OUTPUT/'best.json',{'step':best_step,'eval_loss':best_loss,'source':'verified historical best'})
 (OUTPUT/'tokenizer.json').write_bytes(tokpath.read_bytes())
 (OUTPUT/'fair_corpus.jsonl').write_bytes(fairpath.read_bytes())
 schedule_state={'kind':'stable_cosine_cooldown','start_step':step,'max_extra_steps':CPT_EXTRA_STEPS,'decay_start_fraction':CPT_DECAY_START,'lr_floor_fraction':LR_FLOOR,'last_lr':LR,'last_progress':0.0}
 def save_latest():
  # Only latest full-state + best model-only persist. Old latest survives a failed atomic save.
  require(shutil.disk_usage(OUTPUT).free>4_700_000_000,'insufficient space for atomic latest; stop rather than silently skip')
  legacy_np=np.random.get_state()
  payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'meta':meta,'rng':{'python':random.getstate(),'torch_cpu':torch.get_rng_state(),'torch_cuda_all':torch.cuda.get_rng_state_all(),'numpy_legacy':{'kind':legacy_np[0],'keys':legacy_np[1].tolist(),'pos':legacy_np[2],'has_gauss':legacy_np[3],'cached_gauss':legacy_np[4]},'sampler':rng.bit_generator.state},'resolved_args':summary['recipe'],'lr_policy':dict(schedule_state),'scheduler':dict(schedule_state),'successful_updates':updates,'pending_accumulation':0,'best':{'loss':best_loss,'step':best_step,'bad_evals':bad_evals},'data_hashes':summary['inputs'],'session_summary':dict(summary,status='checkpoint')}
  tmp=OUTPUT/'latest.pt.tmp'
  try:
   torch.save(payload,tmp)
   with tmp.open('rb') as f:os.fsync(f.fileno())
   # ZIP CRC verification + structural mmap read, before replacing last known-good state.
   import zipfile
   with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'new latest ZIP CRC failed')
   chk=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True)
   require(chk['step']==step and len(chk['optimizer']['state'])==292 and chk['pending_accumulation']==0,'new latest verification failed')
   del chk
   os.replace(tmp,OUTPUT/'latest.pt')
   (OUTPUT/'latest.txt').write_text('latest.pt\n')
   atomic_json(OUTPUT/'latest.json',{'step':step,'successful_updates':updates,'sha256':sha(OUTPUT/'latest.pt'),'best_loss':best_loss,'best_step':best_step})
  finally:
   if tmp.exists():tmp.unlink()
 def save_best():
  require(shutil.disk_usage(OUTPUT).free>850_000_000,'insufficient space for atomic best')
  tmp=OUTPUT/'best.pt.tmp'
  sd={k:(v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k,v in model.state_dict().items()}
  try:
   torch.save({'model':sd,'step':step,'meta':dict(meta,model_only=True,fp16=True),'eval_loss':best_loss},tmp)
   chk=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True)
   require(chk['step']==step and all(torch.isfinite(v).all().item() for v in chk['model'].values()),'best save verification failed')
   del chk;os.replace(tmp,OUTPUT/'best.pt')
   atomic_json(OUTPUT/'best.json',{'step':best_step,'eval_loss':best_loss,'sha256':sha(OUTPUT/'best.pt'),**metrics})
  finally:
   if tmp.exists():tmp.unlink()
 # Initial output is resumable even if the notebook is interrupted very early.
 save_latest();last_save=time.monotonic();start_train=time.monotonic();start_step=step
 train_allowance=deadline-start_train
 require(train_allowance>600,'not enough room for stable+cooldown stage')
 summary['status']='training';stop='time_budget';loss_sum=0.;metrics=first
 with (OUTPUT/'metrics.jsonl').open('a',buffering=1) as log:
  log.write(json.dumps({'step':step,'phase':'preflight',**first})+'\n')
  while time.monotonic()<deadline and step-start_step<CPT_EXTRA_STEPS:
   # Whichever limit (tokens or wall budget) arrives first still gets a full cooldown.
   progress=min(1.,max((step-start_step+1)/CPT_EXTRA_STEPS,(time.monotonic()-start_train)/train_allowance))
   decay=max(0.,min(1.,(progress-CPT_DECAY_START)/(1-CPT_DECAY_START)))
   lr_now=LR*(LR_FLOOR+(1-LR_FLOOR)*.5*(1+math.cos(math.pi*decay)))
   for g in opt.param_groups:g['lr']=lr_now
   schedule_state.update(last_lr=lr_now,last_progress=progress,elapsed_train_seconds=time.monotonic()-start_train,planned_train_seconds=train_allowance)
   opt.zero_grad(set_to_none=True);train_loss=0.
   # Deadline only stops at optimizer boundary; no unsaved partial accumulated gradients.
   for micro in range(ACCUM):
    x,y=get_batch(train,BATCH,rng,device)
    with amp(device):_,loss=model(x,y)
    require(torch.isfinite(loss).item(),'nonfinite training loss')
    train_loss+=float(loss.detach())/ACCUM
    scaler.scale(loss/ACCUM).backward()
   scaler.unscale_(opt);gradnorm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   before=int(next(iter(opt.state.values()))['step'].item())
   scaler.step(opt);scaler.update();step+=1
   after=int(next(iter(opt.state.values()))['step'].item());updates+=after-before
   opt.zero_grad(set_to_none=True);loss_sum+=train_loss
   if (step-start_step)%50==0:
    row={'step':step,'phase':'train','loss':loss_sum/50,'lr':opt.param_groups[0]['lr'],'successful_updates':updates,'tokens_per_sec':(step-start_step)*BATCH*ACCUM*CTX/(time.monotonic()-start_train),'scaler_scale':scaler.get_scale()}
    log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True);loss_sum=0.
   if step%EVAL_EVERY==0 or (progress>=.98 and (step-start_step)%50==0):
    metrics=evaluate(model,val,tok,corpus,device);row={'step':step,'phase':'eval',**metrics};log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
    # Selection uses unchanged legacy validation. Fair BPB is a secondary report / degradation gate.
    if metrics['fair_bpb']>first['fair_bpb']*1.10:stop='fair_bpb_degraded_over_10_percent';break
    if metrics['old_val_ce']<best_loss-1e-4:
     best_loss=metrics['old_val_ce'];best_step=step;bad_evals=0;save_best()
    else:bad_evals+=1
    if bad_evals>=PATIENCE and progress>=.98:stop='early_stop_after_near_complete_cooldown';break
   if time.monotonic()-last_save>=CHECKPOINT_SECONDS:
    summary.update(end_step=step,best_step=best_step,best_val_loss=best_loss,latest_metrics=metrics,successful_updates=updates)
    save_latest();last_save=time.monotonic();atomic_json(OUTPUT/'train_summary.json',summary)
  if step-start_step>=CPT_EXTRA_STEPS:stop='planned_steps_cooldown_complete'
  metrics=evaluate(model,val,tok,corpus,device)
  if metrics['fair_bpb']<=first['fair_bpb']*1.10 and metrics['old_val_ce']<best_loss-1e-4:
   best_loss=metrics['old_val_ce'];best_step=step;save_best()
  summary.update(status='complete',stop_reason=stop,end_step=step,additional_counter_steps=step-start_step,token_presentations=(step-start_step)*BATCH*ACCUM*CTX,best_step=best_step,best_val_loss=best_loss,last_metrics=metrics,successful_updates=updates,training_seconds=time.monotonic()-start_train)
  save_latest();log.write(json.dumps({'step':step,'phase':'final',**metrics})+'\n')
  summary.update(best_checkpoint_sha256=sha(OUTPUT/'best.pt'),last_lr=opt.param_groups[0]['lr'],scheduler=schedule_state)
  # Samples are evaluation artifacts, NEVER SFT targets.
  prompts=json.loads(prompt_path.read_text())['prompts']
  (OUTPUT/'frozen_prompts.json').write_bytes(prompt_path.read_bytes())
  with (OUTPUT/'samples.txt').open('w')as f:
   model.eval()
   for name,prompt in prompts:
    for temp in [.7,1.0]:
     torch.manual_seed(20261109);x=torch.tensor([tok.encode(prompt).ids],device=device)
     with torch.inference_mode(),amp(device):y=model.generate(x,max_new=48,temperature=temp,top_k=40,eos_id=1)
     text=tok.decode(y[0,x.shape[1]:].tolist())
     f.write(f'=== {name} T={temp} seed=20261109 ===\nPROMPT:\n{prompt}\nUNVERIFIED CONTINUATION:\n{text}\n\n')
 summary['outputs']=[{'file':p.name,'bytes':p.stat().st_size} for p in OUTPUT.iterdir() if p.is_file()]
try:
 main()
except BaseException as exc:
 summary.update(status='failed_closed',error=type(exc).__name__+': '+str(exc))
 traceback.print_exc()
 raise
finally:
 summary['end_et']=datetime.now(ZoneInfo('America/New_York')).isoformat()
 summary['total_wall_seconds']=time.monotonic()-START_WALL
 atomic_json(OUTPUT/'train_summary.json',summary)
 print('SUMMARY',json.dumps(summary,default=str),flush=True)
