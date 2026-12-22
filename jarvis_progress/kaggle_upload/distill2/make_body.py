"""Derive distill2_body.py from the unchanged DISTILL-1 body by exact, asserted replacements (keeps every DISTILL-1 check)."""
from pathlib import Path
src=Path('distill1_body_REFERENCE.py').read_text()
def rep(old,new,count=1):
    global src
    n=src.count(old)
    if n!=count:raise SystemExit(f'expected {count} hit(s), got {n}: {old[:80]!r}')
    src=src.replace(old,new)
# --- constants + init pin
rep("EXPECTED_BASE_PARAMS=319121408\n","EXPECTED_BASE_PARAMS=319121408\nDISTILL1_PREREG='8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb'\nD8_LAYER_MAP=[0,3,6,9,13,16,19,23]\n")
rep("require(PREREG_SHA!='__PREREG_SHA_FILLED_BY_BUILD__' and len(PREREG_SHA)==64 and len(AMENDMENT_01_SHA)==64,'prereg/amendment sha not pinned')",
    "require(PREREG_SHA!='__PREREG_SHA_FILLED_BY_BUILD__' and len(PREREG_SHA)==64,'prereg sha not pinned');require(len(D8_INIT_SHA)==64,'init sha not pinned')")
# --- summary/recipe
rep("summary={'status':'initializing','stage':'distill1','training_enabled':RUN_TRAINING,'local_smoke':LOCAL,'prereg_sha256':PREREG_SHA,'amendment_01_sha256':AMENDMENT_01_SHA,'voice_items_sha256':VOICE_ITEMS_SHA,",
    "summary={'status':'initializing','stage':'distill2','training_enabled':RUN_TRAINING,'local_smoke':LOCAL,'prereg_sha256':PREREG_SHA,'init_checkpoint_sha256':D8_INIT_SHA,'voice_items_sha256':VOICE_ITEMS_SHA,")
rep("""  'lr':LR,'lr_floor_frac':LR_FLOOR_FRAC,'warmup_frac':WARMUP_FRAC,'weight_decay':WEIGHT_DECAY,'micro':MICRO,'accum':ACCUM,'ctx':CTX,'epochs_max':EPOCHS,'eval_every':EVAL_EVERY,'patience':PATIENCE,
  'loss':'(CE_assist + 1.0*KL_assist)/n_assist + 0.5*KL_prompt/n_prompt, T=1, KL(teacher||student)','kl_assist_w':KL_ASSIST_W,'kl_prompt_w':KL_PROMPT_W,'kl_temp':KL_TEMP,
  'replay':'ALL round-1 train examples','r1_val_slack':R1_VAL_SLACK,'hours':HOURS},'auto_deploy':False,'students':{}}""",
"""  'init':'DISTILL-1 D8 best checkpoint (step 3500, sha '+D8_INIT_SHA+')','lr':LR,'lr_floor_frac':LR_FLOOR_FRAC,'warmup_steps':WARMUP_STEPS,'lr_schedule':'linear warmup then cosine over the WALL-CLOCK train cap to the floor',
  'weight_decay':WEIGHT_DECAY,'micro':MICRO,'groups_r1':GROUPS_R1,'groups_r2':GROUPS_R2,'ctx':CTX,'eval_every':EVAL_EVERY,'patience':PATIENCE,
  'loss':'[sum_src W_CE[src]*CE_src + W_KLA[src]*KLA_src]/n_assist + [sum_src W_KLP[src]*KLP_src]/n_prompt, T=1, KL(teacher||student)','w_ce':W_CE,'w_kla':W_KLA,'w_klp':W_KLP,'kl_temp':KL_TEMP,
  'replay':'round-1 = 50% of every optimizer step (2 of 4 micro-batches), separate shuffled pools','selection':'0.3*r2_val_ce(all 1860) + 0.7*r1_val_ce(all 697)','r1_val_slack':R1_VAL_SLACK,'hours':HOURS},'auto_deploy':False,'students':{}}""")
# --- r1 alignment + sources (reporting) after the round-2 audit
rep("# eval items must not occur as training questions\n",
"""r1src={'train':[],'val':[],'test':[]};i1={'train':0,'val':0,'test':0}
 with opener(d1,'examples.jsonl.gz') as f:
  for line in f:
   r=json.loads(line);s=r['split'];i=i1[s];i1[s]+=1;ids,m=A1[s];target=ids[i][m[i]].tolist()
   require(target[-1]==1 and tok.decode(target[:-1])==r['answer'],'round-1 labels do not match the human target');r1src[s].append(r['source'])
 require(all(i1[k]==len(A1[k][0]) for k in i1),'round-1 row counts differ')
 # eval items must not occur as training questions
""")
rep("trainids=np.concatenate([np.asarray(A2['train'][0]),np.asarray(A1['train'][0])]);trainmask=np.concatenate([np.asarray(A2['train'][1]),np.asarray(A1['train'][1])])",
    "r2tr_ids,r2tr_mask=np.asarray(A2['train'][0]),np.asarray(A2['train'][1]);r1tr_ids,r1tr_mask=np.asarray(A1['train'][0]),np.asarray(A1['train'][1])\n trainids=r2tr_ids  # LOCAL smoke row picker only")
# --- val metrics: full val splits (val only; test subsets unchanged)
rep(" lim=4 if LOCAL else 256\n"," lim=4 if LOCAL else 10**9  # DISTILL-2: ALL val rows (r2 1860, r1 697); test subsets below unchanged from DISTILL-1\n")
rep("""  out['r1_test_ce']=assistant_ce(m,t1ids,t1mask,d,np.arange(min(4 if LOCAL else 512,len(t1ids))))
  if not LOCAL:""","""  out['r1_test_ce']=assistant_ce(m,t1ids,t1mask,d,np.arange(min(4 if LOCAL else 512,len(t1ids))))
  if not LOCAL:
   for s in sorted(set(r1src['val'])):  # reporting only
    out['r1_val_ce:'+s]=assistant_ce(m,v1ids,v1mask,d,[i for i,x in enumerate(r1src['val']) if x==s])
    out['r1_test512_ce:'+s]=assistant_ce(m,t1ids,t1mask,d,[i for i,x in enumerate(r1src['test'][:512]) if x==s])""")
rep("summary.update(status='preflight_passed',teacher_summary=str(s3path),audited_round2_targets=audited,train_mix_examples=int(len(trainids)),round1_replay_examples=int(len(A1['train'][0])),ref_sft800=ref_sft800,ref_sft3_teacher=ref_sft3)",
    "summary.update(status='preflight_passed',teacher_summary=str(s3path),audited_round2_targets=audited,round2_train_examples=int(len(r2tr_ids)),round1_replay_examples=int(len(r1tr_ids)),ref_sft800=ref_sft800,ref_sft3_teacher=ref_sft3)")
rep(" n_train=len(trainids)\n","")
# --- student init: DISTILL-1 D8 checkpoint instead of depth-pruned teacher
rep("   torch.manual_seed(SEED);model,arch=build_student(merged,layer_map,expected);model.to(dev).train()\n",
"""   require(name=='D8' and layer_map==D8_LAYER_MAP,'DISTILL-2 trains D8 only')
   ip=[p for p in INPUT_ROOT.rglob('student_D8_best.pt') if sha(p)==D8_INIT_SHA];require(len(ip)==1,'attach exactly ONE DISTILL-1 output with student_D8_best.pt sha '+D8_INIT_SHA)
   ick=torch.load(ip[0],map_location='cpu',weights_only=True)
   require(ick['stage']=='distill1' and ick['student']=='D8' and list(ick['layer_map'])==D8_LAYER_MAP and ick['step']==D8_INIT_STEP and ick['prereg_sha256']==DISTILL1_PREREG,'init is not the DISTILL-1 D8 best checkpoint')
   require(ick['teacher']=={'sft800_sha256':SFT800_SHA,'sft3_adapter_sha256':SFT3_ADAPTER_SHA} and ick['tokenizer_sha256']==EXPECTED_TOK and ick['meta']['arch']==dict(EXPECTED_ARCH,n_layers=8),'init lineage/arch mismatch')
   torch.manual_seed(SEED);arch=dict(ick['meta']['arch']);model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=False,**arch);model.load_state_dict(ick['model'],strict=True)
   require(model.lm_head.weight.data_ptr()==model.tok_emb.weight.data_ptr() and count_parameters(model,False)==expected,'init param count / tie');summary['init_checkpoint']={'path':str(ip[0]),'step':ick['step'],'distill1_val':ick['metrics']};del ick;model.to(dev).train()
""")
rep("""'stage':'distill1','student':name,'layer_map':layer_map,'step':step,""","""'stage':'distill2','student':name,'layer_map':layer_map,'step':step,'init_checkpoint_sha256':D8_INIT_SHA,""")
# --- optimizer / schedule / sampling
rep("""   micro,accum=(2,1) if LOCAL else (MICRO,ACCUM)
   spe=math.ceil(n_train/(micro*accum));total=spe*EPOCHS;warm=max(1,int(total*WARMUP_FRAC))
""","""   micro=2 if LOCAL else MICRO;g1,g2=(1,1) if LOCAL else (GROUPS_R1,GROUPS_R2);warm=1 if LOCAL else WARMUP_STEPS
""")
rep("   sel=lambda mm:.5*(mm['r2_val_ce']+mm['r1_val_ce'])  # AMENDMENT_01 selection metric\n",
    "   sel=lambda mm:SEL_W_R2*mm['r2_val_ce']+SEL_W_R1*mm['r1_val_ce']  # DISTILL-2 selection (E2 is the binding gate)\n")
rep("""   rng=np.random.default_rng(SEED+si);order=rng.permutation(n_train);cursor=0;epoch=0;step=0;t0=time.monotonic()
   deadline=min(t0+cap,global_deadline-FINAL_RESERVE_SECONDS) if not LOCAL else t0+600
   stop='time_budget';max_steps=2 if LOCAL else 10**9;tokens=0
   while time.monotonic()<deadline and step<max_steps:
    if cursor>=n_train:
     epoch+=1;cursor=0;order=rng.permutation(n_train)
     if epoch>=EPOCHS:stop='epochs_complete';break
    ix=short[(step*micro)%8:(step*micro)%8+micro] if LOCAL else order[cursor:cursor+micro*accum]
    cursor+=micro*accum
    groups=[np.sort(ix[i:i+micro]) for i in range(0,len(ix),micro)]
    n_as=0;n_pr=0
    for g in groups:
     _,yy,pp=trimmed_batch(trainids,trainmask,g,'cpu');n_as+=int((yy!=-100).sum());n_pr+=int(pp.sum())
    require(n_as>0 and n_pr>0,'empty step')
    lr_now=LR*(step+1)/warm if step<warm else LR*(LR_FLOOR_FRAC+(1-LR_FLOOR_FRAC)*.5*(1+math.cos(math.pi*min(1.,(step-warm)/max(1,total-warm)))))
""","""   rng=np.random.default_rng(SEED+si)
   pools={'r1':[r1tr_ids,r1tr_mask,rng.permutation(len(r1tr_ids)),0,0],'r2':[r2tr_ids,r2tr_mask,rng.permutation(len(r2tr_ids)),0,0]}  # ids,mask,order,cursor,epochs
   def take(src,k):
    P=pools[src]
    if P[3]+k>len(P[2]):P[2]=rng.permutation(len(P[2]));P[3]=0;P[4]+=1
    out=np.sort(P[2][P[3]:P[3]+k]);P[3]+=k;return out
   epoch=0;step=0;t0=time.monotonic()
   cap_eff=min(cap,global_deadline-FINAL_RESERVE_SECONDS-t0) if not LOCAL else 600
   deadline=t0+cap_eff
   stop='time_budget';max_steps=2 if LOCAL else 10**9;tokens=0
   while time.monotonic()<deadline and step<max_steps:
    if LOCAL:groups=[('r1',np.sort(np.argsort(row_lengths(r1tr_ids[:2000]))[:2])),('r2',np.sort(short[(step*micro)%8:(step*micro)%8+micro]))]
    else:groups=[('r1',take('r1',micro)) for _ in range(g1)]+[('r2',take('r2',micro)) for _ in range(g2)]
    epoch=pools['r2'][4]
    n_as=0;n_pr=0
    for srcname,g in groups:
     _,yy,pp=trimmed_batch(pools[srcname][0],pools[srcname][1],g,'cpu');n_as+=int((yy!=-100).sum());n_pr+=int(pp.sum())
    require(n_as>0 and n_pr>0,'empty step')
    frac=min(1.,(time.monotonic()-t0)/max(1.,cap_eff))
    lr_now=LR*(step+1)/warm if step<warm else LR*(LR_FLOOR_FRAC+(1-LR_FLOOR_FRAC)*.5*(1+math.cos(math.pi*frac)))
""")
rep("""    for g in groups:
     x,y,pm=trimmed_batch(trainids,trainmask,g,dev)""","""    for srcname,g in groups:
     x,y,pm=trimmed_batch(pools[srcname][0],pools[srcname][1],g,dev)""")
rep("     loss=(ce+KL_ASSIST_W*ka)/n_as+KL_PROMPT_W*kp/n_pr\n","     loss=(W_CE[srcname]*ce+W_KLA[srcname]*ka)/n_as+W_KLP[srcname]*kp/n_pr\n")
rep("""    if (not LOCAL and step%EVAL_EVERY==0):
     mt=val_metrics(model,dev);model.train();ok=mt['r1_val_ce']<=r1_cap""","""    if (not LOCAL and step%EVAL_EVERY==0):
     mt=val_metrics(model,dev);model.train();ok=mt['r1_val_ce']<=r1_cap;mt['r1_epochs']=pools['r1'][4]+pools['r1'][3]/len(pools['r1'][2]);mt['r2_epochs']=pools['r2'][4]+pools['r2'][3]/len(pools['r2'][2])""")
rep("     if sel(mt)<best-1e-4:best=sel(mt);best_step=step;bad=0;save(step,mt)\n","     if sel(mt)<best-1e-4:best=sel(mt);best_step=step;bad=0;save(step,{k:v for k,v in mt.items() if not k.endswith('_epochs')})\n")
rep("   st={'status':'trained','stop_reason':stop,'steps':step,'epochs_completed':epoch,",
    "   st={'status':'trained','stop_reason':stop,'steps':step,'r1_epochs':pools['r1'][4]+pools['r1'][3]/len(pools['r1'][2]),'r2_epochs':pools['r2'][4]+pools['r2'][3]/len(pools['r2'][2]),'train_cap_effective_s':cap_eff,")
Path('distill2_body.py').write_text(src);print('ok',len(src))
