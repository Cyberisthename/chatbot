EXPECTED_ARCH={'d_model':1024,'n_layers':24,'n_heads':16,'d_ff':4096,'max_seq_len':512}
EXPECTED_TOK='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
SOURCE_SFT_SHA='7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623'  # SFT-800 (round 1 best), the ONLY allowed start point
ROUND1_MANIFEST='b76a0779d152bb00f8413ba7dd3f6dffa93161bdccb72d32b4afdfbe050fb637'
R1_UNPACKED={'examples.jsonl.gz':'e83ca4fc147574bc57864c63707366587d217bd96f5e923a4f48eaa9c1a438d8'}  # round-1 examples.jsonl as unpacked by Kaggle
LEGACY_VAL='3a3925d9e38633fc487adef36a808a99084bacbcf63556b1a1d2a07f1a2597bb'
FAIR='6119550b3841e4272912f4a664a1545e5396e1eb659de38abf8d67e1cda78e10';PROMPTS='851dd171e836a82d74930bf1348ae08a4797f729d8023cddca59997b3259c34a'
# Base-preservation limits are ABSOLUTE vs the original CPT cooldown baseline (step 17681), so drift cannot accumulate across rounds.
CPT_OLD_CE=3.0885776400566103;CPT_FAIR_BPB=1.6163592350568547
OUTPUT.mkdir(parents=True,exist_ok=True)
summary={'status':'initializing','stage':'human_sft2','training_enabled':RUN_TRAINING,'start_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'versions':{'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version()},'recipe':{'hours_total_budget':HOURS,'batch':BATCH,'accum':ACCUM,'context':CTX,'peak_lr':LR,'epochs_max':EPOCHS,'weight_decay':.01,'replay_round1_train_examples':REPLAY_ROUND1,'loss':'assistant targets + EOS only, token-weighted across accumulated batch','fresh_optimizer_intentional':True,'warmup_fraction':.03,'lr_schedule':'warmup + cosine to 1% floor','physical_cuda_devices_used':1},'auto_deploy':False}
def load_sft_batch(ids,masks,index,device):
 a=np.array(ids[index],dtype=np.int64);m=np.array(masks[index],dtype=np.bool_)
 x=torch.from_numpy(a[:,:-1].copy()).to(device);y=torch.from_numpy(np.where(m[:,1:],a[:,1:],-100).copy()).to(device)
 require(bool((y!=-100).any()),'batch has no assistant targets');return x,y
@torch.no_grad()
def assistant_eval(model,ids,masks,device,maximum=256,rows=None):
 model.eval();nll=0.;nt=0;n=min(len(ids),maximum);sel=np.arange(len(ids))[:n] if rows is None else np.asarray(rows)[:maximum];n=len(sel)
 for i in range(0,n,BATCH):
  x,y=load_sft_batch(ids,masks,sel[i:i+BATCH],device)
  with amp(device):logits,_=model(x)
  nll+=float(F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum'));nt+=int((y!=-100).sum())
 model.train();return {'assistant_val_ce':nll/max(1,nt),'assistant_val_ppl':math.exp(min(20,nll/max(1,nt))),'assistant_val_loss_tokens':nt,'assistant_val_examples':n}
SAMPLE_PROMPTS=[('greet_nofacts','FACTS:\n\nUSER:\nhi\nJARVIS:\n'),('greet_grounded',"FACTS:\nHey! How's your day going?\nUSER:\nhi\nJARVIS:\n"),
 ('smalltalk_history','FACTS:\n\nHISTORY:\nUSER: hi\nJARVIS: Hey! How is your day going?\nUSER:\ngood you\nJARVIS:\n'),
 ('feeling_sad','FACTS:\nI hear you — that sounds difficult. Would you like ideas, a distraction, or just someone to listen?\nUSER:\nI\'m sad\nJARVIS:\n'),
 ('feeling_nofacts',"FACTS:\n\nUSER:\nI'm really stressed about my exams\nJARVIS:\n"),
 ('fact_rephrase','FACTS:\nParis.\nUSER:\nWhat is the capital of France?\nJARVIS:\n'),
 ('user_taught','FACTS:\nEarlier you said: “I like basketball”. That is from you, not independently verified.\nUSER:\nwhat sport do I like?\nJARVIS:\n'),
 ('checked_math','FACTS:\nCorrect — 8 + 5 = 13. Want another practice problem?\nUSER:\n13\nJARVIS:\n'),
 ('thanks','FACTS:\nYou\'re welcome. I\'m here if you want to keep talking.\nUSER:\nthanks\nJARVIS:\n')]
def generate(model,ids,device,temp,max_new=40):
 x=torch.tensor([ids],device=device);out=[]
 with torch.inference_mode(),amp(device):
  for _ in range(max_new):
   logits,_=model(x[:,-CTX:]);s=logits[:,-1,:].float()
   if temp<=0:nxt=int(s.argmax())
   else:
    s=s/temp;s[:,[0,2]]=float('-inf');v,_=torch.topk(s,40);s[s<v[:,[-1]]]=float('-inf');nxt=int(torch.multinomial(torch.softmax(s,-1),1))
   if nxt==1:break
   out.append(nxt);x=torch.cat([x,torch.tensor([[nxt]],device=device)],1)
 return out
STOPW=set("a an the and or but if then so because as of to in on at by for with from about into is are was were be been am do does did have has had will would can could should i me my you your we our it its they them this that what which who when where why how not no yes very really just too also oh well ok okay".split())
def cwords(s):import re as _re;return {w for w in _re.findall(r"[a-z][a-z']+",s.lower()) if w not in STOPW and len(w)>2}
def grounded_probe(model,tok,rows,device,n=200):
 """Faithfulness probe on held-out grounded rephrase tests (EVAL ONLY, never targets): greedy reply, fraction of content words not in FACTS+USER."""
 model.eval();bad=0;tot=0;exact_copy=0;empty=0;k=0
 for r in rows[:n]:
  ids=[1]+tok.encode(r['prefix']).ids;out=tok.decode(generate(model,ids,device,0,48)).split('\n')[0].strip();k+=1
  if not out:empty+=1;continue
  w=cwords(out);extra=w-cwords(r['facts']+' '+r['question']);tot+=1;bad+=bool(len(extra)>.2*max(1,len(w)))
  exact_copy+=out.strip().lower()==r['facts'].strip().lower()
 model.train();return {'probe_examples':k,'probe_empty':empty,'probe_unsupported_rate':bad/max(1,tot),'probe_exact_copy_rate':exact_copy/max(1,tot)}
def write_samples(model,tok,device,tag):
 model.eval()
 with (OUTPUT/f'samples_{tag}.txt').open('w')as f:
  f.write('EVALUATION ONLY; NEVER reuse these machine continuations as training data.\n')
  for name,p in SAMPLE_PROMPTS:
   for temp in [0,.65]:
    torch.manual_seed(20261112);ids=[1]+tok.encode(p).ids;out=tok.decode(generate(model,ids,device,temp,40))
    f.write(f'=== {name} T={temp} ===\n{p}{out}\n\n')
 model.train()
def main():
 import gzip
 require(not RUN_TRAINING or not LOCAL_CPU_PREFLIGHT,'CPU mode is preflight-only')
 require(LOCAL_CPU_PREFLIGHT or torch.cuda.is_available(),'CUDA unavailable; never silently train on CPU')
 device=torch.device('cpu'if LOCAL_CPU_PREFLIGHT else'cuda:0');torch.set_num_threads(4)
 if device.type=='cuda':
  require('T4'in torch.cuda.get_device_name(0),'T4 recipe requires inspection on different hardware');summary['cuda_devices']=[torch.cuda.get_device_name(i)for i in range(torch.cuda.device_count())]
 # ---- source: the completed round-1 SFT notebook OUTPUT whose best.pt is SFT-800
 cands=[]
 for p in INPUT_ROOT.rglob('train_summary.json'):
  try:d=json.loads(p.read_text())
  except Exception:continue
  if d.get('stage')=='human_sft' and d.get('status')=='complete' and d.get('best_checkpoint_sha256')==SOURCE_SFT_SHA:cands.append((p,d))
 require(len(cands)==1,'attach exactly ONE completed round-1 SFT notebook output (jarvis-medium-human-sft, best = SFT-800)')
 srcsum_path,srcsum=cands[0];base=srcsum_path.parent;bestpath=base/'best.pt'
 require(bestpath.is_file() and sha(bestpath)==SOURCE_SFT_SHA,'SFT-800 best.pt hash mismatch')
 tokpath=base/'tokenizer.json';require(sha(tokpath)==EXPECTED_TOK,'wrong tokenizer')
 fairpath=base/'fair_corpus.jsonl';require(sha(fairpath)==FAIR,'wrong fair corpus')
 require(sha(base/'frozen_prompts.json')==PROMPTS,'fixed prompt set differs')
 tok=Tokenizer.from_file(str(tokpath))
 # ---- round-2 dataset (new) and round-1 dataset (replay + anti-forgetting eval); the round-1 output folder also holds a copy of SFT_MANIFEST.json, so pick the folder that has the arrays
 m2=[p for p in INPUT_ROOT.rglob('SFT2_MANIFEST.json')];require(len(m2)==1,'attach exactly one jarvis-human-sft2 dataset')
 require(sha(m2[0])==EXPECTED_SFT2_MANIFEST,'SFT2 dataset revision differs from the reviewed package');mf2=json.loads(m2[0].read_text());d2=m2[0].parent
 require(mf2['no_external_model_used'] and mf2['persona_examples_included']==0 and mf2['tokenizer_sha256']==EXPECTED_TOK and mf2['round1_manifest_sha256']==ROUND1_MANIFEST,'unexpected round-2 manifest')
 m1=[p for p in INPUT_ROOT.rglob('SFT_MANIFEST.json') if (p.parent/'train_ids.npy').exists() and sha(p)==ROUND1_MANIFEST];require(len(m1)==1,'attach the unchanged lanneryen/jarvis-human-sft dataset (round 1)')
 mf1=json.loads(m1[0].read_text());d1=m1[0].parent
 def verify(mf,data):
  for f in mf['files']:
   p=data/f['file']
   if f['file'].endswith('.jsonl.gz') and not p.exists():  # Kaggle may unpack .gz uploads
    p=data/f['file'][:-3];want=f.get('unpacked_sha256') or R1_UNPACKED.get(f['file'])
    require(p.exists() and want and sha(p)==want,'input hash mismatch (unpacked): '+f['file']);continue
   require(sha(p)==f['sha256'],'input hash mismatch: '+f['file'])
 verify(mf2,d2);verify(mf1,d1)
 def arrays_of(mf,data):
  out={}
  for split in ['train','val','test']:
   ids=np.load(data/(split+'_ids.npy'),mmap_mode='r');m=np.load(data/(split+'_mask.npy'),mmap_mode='r')
   require(ids.dtype==np.uint16 and m.dtype==np.bool_ and ids.shape==m.shape==(mf['splits'][split]['examples'],513),'bad SFT array shape/dtype')
   require(int(ids.max())<16000 and not bool(m[:,0].any()) and bool((m[:,1:].sum(1)>0).all()) and bool((ids[:,0]==1).all()),'bad IDs/masks/BOS')
   out[split]=(ids,m)
  return out
 A2=arrays_of(mf2,d2);A1=arrays_of(mf1,d1)
 # ---- re-audit EVERY round-2 target against its human text, license and mask boundary
 def opener(data,name):
  p=data/name;return gzip.open(p,'rt') if p.exists() else open(data/name[:-3],'rt')
 idx={'train':0,'val':0,'test':0};audited=0;rows2={'train':[],'val':[],'test':[]}
 ALLOWED={'oasst2':'Apache-2.0','topicalchat':'CDLA-Sharing-1.0','wow':'CC-BY-4.0','ed':'CC-BY-4.0'}
 with opener(d2,'examples.jsonl.gz')as f:
  for line in f:
   r=json.loads(line);require(r['human_target']is True,'nonhuman target record');require(r['source'] in ALLOWED and r['license'].startswith(ALLOWED[r['source']]),'unknown source/license')
   if r['source']=='oasst2':require(r['provenance']['synthetic']is False and not r['provenance']['model_name'] and r['provenance']['human_ancestor_ids'],'unverified OASST2 ancestry')
   s=r['split'];i=idx[s];idx[s]+=1;ids,m=A2[s];target=ids[i][m[i]].tolist()
   require(target[-1]==1 and tok.decode(target[:-1])==r['answer'] and hashlib.sha256(r['answer'].encode()).hexdigest()==r['target_sha256'],'assistant labels do not match the human target')
   prefix=[1]+tok.encode(r['prefix']).ids
   require(not bool(m[i,:len(prefix)].any()) and bool(m[i,len(prefix):len(prefix)+len(target)].all()),'prefix/assistant boundary mismatch')
   rows2[s].append({'category':r['category'],'prefix':r['prefix'],'facts':r['facts'],'question':r['question']});audited+=1
 require(all(idx[k]==len(A2[k][0]) for k in idx),'audit row counts differ')
 # ---- training mix: all round-2 train + fixed hash-seeded round-1 replay subset (round-1 rows were audited in round 1; hashes verified above)
 rr=np.random.default_rng(SEED);replay=np.sort(rr.choice(len(A1['train'][0]),size=min(REPLAY_ROUND1,len(A1['train'][0])),replace=False))
 trainids=np.concatenate([np.asarray(A2['train'][0]),np.asarray(A1['train'][0][replay])]);trainmask=np.concatenate([np.asarray(A2['train'][1]),np.asarray(A1['train'][1][replay])])
 v2ids,v2mask=A2['val'];v1ids,v1mask=A1['val']
 val=np.load(matching_input('val_tokens.npy',LEGACY_VAL),mmap_mode='r');require(val.shape==(3999745,)and val.dtype==np.uint16,'legacy val differs')
 corpus=[json.loads(l)for l in fairpath.read_text().splitlines()]
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 if device.type=='cuda':torch.cuda.manual_seed_all(SEED)
 ck=torch.load(bestpath,map_location='cpu',weights_only=True,mmap=True)
 require(ck['meta']['arch']==EXPECTED_ARCH and ck['meta']['attn']=='plain' and ck['meta']['vocab_size']==16000 and ck['stage']=='human_sft' and ck['step']==800,'source is not SFT-800')
 model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=True,**EXPECTED_ARCH).to(device);model.load_state_dict({k:v.float() for k,v in ck['model'].items()},strict=True)
 require(count_parameters(model)==319121408,'wrong parameter count')
 for p in model.parameters():require(torch.isfinite(p).all().item(),'nonfinite source model')
 meta=dict(ck['meta']);src_step=ck['step'];base_step=ck['base_step'];del ck;gc.collect()
 opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01);scaler=torch.amp.GradScaler(device.type)
 require(len(opt.state)==0,'fresh optimizer expected')
 lim=32 if LOCAL_CPU_PREFLIGHT else 256
 def full_eval():
  e=evaluate(model,val,tok,corpus,device);a2=assistant_eval(model,v2ids,v2mask,device,maximum=lim);a1=assistant_eval(model,v1ids,v1mask,device,maximum=lim)
  return {**e,'r2_val_ce':a2['assistant_val_ce'],'r1_val_ce':a1['assistant_val_ce'],'r2_val_tokens':a2['assistant_val_loss_tokens'],'r1_val_tokens':a1['assistant_val_loss_tokens']}
 baseline=full_eval()
 require(abs(baseline['old_val_ce']-srcsum['last_metrics']['old_val_ce'])<.03 or LOCAL_CPU_PREFLIGHT,'SFT-800 old-val score not reproduced')
 def preserve(m):return m['old_val_ce']<=CPT_OLD_CE+.25 and m['fair_bpb']<=CPT_FAIR_BPB*1.05 and m['r1_val_ce']<=baseline['r1_val_ce']+.05
 summary.update(status='preflight_passed_no_training',source_summary=str(srcsum_path),source_sft_step=src_step,source_base_step=base_step,source_sha256=SOURCE_SFT_SHA,sft2_manifest_sha256=EXPECTED_SFT2_MANIFEST,round1_manifest_sha256=ROUND1_MANIFEST,audited_round2_targets=audited,replay_examples=int(len(replay)),train_mix_examples=int(len(trainids)),data=mf2['splits'],baseline=baseline,base_preservation_limits={'old_val_ce_max':CPT_OLD_CE+.25,'fair_bpb_max':CPT_FAIR_BPB*1.05,'r1_val_ce_max':baseline['r1_val_ce']+.05},licenses=sorted({x['license'] for x in mf2['sources']}))
 atomic_json(OUTPUT/'train_summary.json',summary);print('SFT2 PREFLIGHT PASSED',json.dumps(baseline),flush=True)
 if LOCAL_CPU_PREFLIGHT:return
 write_samples(model,tok,device,'sft800_before')
 if not RUN_TRAINING:return
 deadline=START_WALL+HOURS*3600-900;require(deadline-time.monotonic()>900,'insufficient remaining budget')
 require(shutil.disk_usage(OUTPUT).free>10_000_000_000,'need >10GB free for atomic best/latest')
 shutil.copyfile(bestpath,OUTPUT/'best.pt')
 for name in ['tokenizer.json','fair_corpus.jsonl','frozen_prompts.json']:shutil.copyfile(base/name,OUTPUT/name)
 shutil.copyfile(m2[0],OUTPUT/'SFT2_MANIFEST.json')
 rng=np.random.default_rng(SEED);order=rng.permutation(len(trainids));epoch=0;cursor=0;step=0;updates=0;input_tokens=0;loss_tokens=0
 total_steps=math.ceil(len(trainids)/(BATCH*ACCUM))*EPOCHS;warmup=max(1,int(total_steps*.03));best_loss=baseline['r2_val_ce'];best_step=0;bad=0;best_is_new=False;metrics=baseline
 start_train=time.monotonic();last_save=start_train;stop='time_budget'
 def save_best():
  tmp=OUTPUT/'best.pt.tmp'
  try:
   sd={k:(v.detach().cpu().half()if v.is_floating_point()else v.detach().cpu())for k,v in model.state_dict().items()}
   torch.save({'model':sd,'step':step,'source_sft_step':src_step,'base_step':base_step,'stage':'human_sft2','meta':dict(meta,model_only=True,fp16=True),'metrics':metrics},tmp)
   chk=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True);require(chk['step']==step,'best save verification failed');del chk
   os.replace(tmp,OUTPUT/'best.pt');atomic_json(OUTPUT/'best.json',{'sft2_step':step,'r2_val_ce':best_loss,'metrics':metrics,'sha256':sha(OUTPUT/'best.pt')})
  finally:
   if tmp.exists():tmp.unlink()
 atomic_json(OUTPUT/'best.json',{'sft2_step':0,'is_new':False,'source':'unchanged SFT-800','r2_val_ce':best_loss,'sha256':sha(OUTPUT/'best.pt')})
 summary['status']='training'
 with (OUTPUT/'metrics.jsonl').open('a',buffering=1)as log:
  log.write(json.dumps({'step':0,'phase':'baseline',**baseline})+'\n')
  while epoch<EPOCHS and time.monotonic()<deadline:
   if cursor>=len(order):epoch+=1;cursor=0;order=rng.permutation(len(trainids))
   if epoch>=EPOCHS:stop='epochs_complete';break
   ix=np.sort(order[cursor:min(cursor+BATCH*ACCUM,len(order))]);cursor+=len(ix)
   denominator=int(trainmask[ix,1:].sum());require(denominator>0,'empty effective assistant batch')
   progress=min(1.,max((step+1)/total_steps,(time.monotonic()-start_train)/(deadline-start_train)))
   lr_now=LR*(step+1)/warmup if step<warmup else LR*(.01+.99*.5*(1+math.cos(math.pi*min(1.,max((step-warmup)/max(1,total_steps-warmup),progress)))))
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
    row={'step':step,'epoch':epoch,'phase':'train','assistant_ce':nll/denominator,'lr':lr_now,'input_tokens_padded':input_tokens,'tokens_per_sec':input_tokens/(time.monotonic()-start_train),'successful_updates':updates};log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
   if step%200==0 or cursor>=len(order):
    metrics=full_eval();ok=preserve(metrics);log.write(json.dumps({'step':step,'phase':'eval','preserve':ok,**metrics})+'\n');print('EVAL',step,json.dumps(metrics),'preserve',ok,flush=True)
    if metrics['r2_val_ce']<best_loss-1e-4 and ok:best_loss=metrics['r2_val_ce'];best_step=step;bad=0;best_is_new=True;save_best()
    else:bad+=1
    if not ok and (metrics['old_val_ce']>CPT_OLD_CE+.5 or metrics['fair_bpb']>CPT_FAIR_BPB*1.15 or metrics['r1_val_ce']>baseline['r1_val_ce']+.25):stop='base_preservation_gate';break
    if bad>=4:stop='early_stop_4_evaluations';break
   if time.monotonic()-last_save>=900:
    summary.update(end_step=step,best_step=best_step,best_r2_val_ce=best_loss,latest_metrics=metrics);last_save=time.monotonic();atomic_json(OUTPUT/'train_summary.json',summary)
  metrics=full_eval();ok=preserve(metrics)
  if metrics['r2_val_ce']<best_loss-1e-4 and ok:best_loss=metrics['r2_val_ce'];best_step=step;best_is_new=True;save_best()
  # ---- held-out tests on the SELECTED best weights (reload), per category, + round-1 test + grounded faithfulness probe
  ckb=torch.load(OUTPUT/'best.pt',map_location='cpu',weights_only=True,mmap=True);model.load_state_dict({k:v.float() for k,v in ckb['model'].items()},strict=True);del ckb
  t2ids,t2mask=A2['test'];t1ids,t1mask=A1['test'];cats=sorted({r['category'] for r in rows2['test']})
  test={'r2_test_ce_all':assistant_eval(model,t2ids,t2mask,device,maximum=4000)['assistant_val_ce'],'r1_test_ce':assistant_eval(model,t1ids,t1mask,device,maximum=512)['assistant_val_ce']}
  for c in cats:
   sel=[i for i,r in enumerate(rows2['test']) if r['category']==c];test['r2_test_ce:'+c]=assistant_eval(model,t2ids,t2mask,device,maximum=1000,rows=sel)['assistant_val_ce'];test['r2_test_n:'+c]=len(sel)
  probe=grounded_probe(model,tok,[r for r in rows2['test'] if r['category']=='wow_grounded'],device)
  write_samples(model,tok,device,'selected_best')
  summary.update(status='complete',stop_reason=stop,end_step=step,epochs_fully_completed=epoch,successful_updates=updates,input_tokens_padded=input_tokens,assistant_loss_tokens=loss_tokens,best_step=best_step,best_r2_val_ce=best_loss,best_is_new=best_is_new,best_checkpoint_sha256=sha(OUTPUT/'best.pt'),last_metrics=metrics,last_passes_preservation=ok,held_out_test_on_best=test,grounded_probe_on_best=probe,training_seconds=time.monotonic()-start_train,promotion='NOT authorized automatically; download, frozen staging eval + live regression gates + Lanner review required')
  log.write(json.dumps({'step':step,'phase':'final',**metrics,**test,**probe})+'\n')
try:
 main()
except BaseException as exc:
 summary.update(status='failed_closed',error=type(exc).__name__+': '+str(exc));traceback.print_exc();raise
finally:
 summary['end_et']=datetime.now(ZoneInfo('America/New_York')).isoformat();summary['total_wall_seconds']=time.monotonic()-START_WALL
 atomic_json(OUTPUT/'train_summary.json',summary);print('SUMMARY',json.dumps(summary,default=str),flush=True)
