"""Derive distill3_body.py from the unchanged DISTILL-2 body by exact, asserted replacements (keeps every DISTILL-2 check)."""
from pathlib import Path
src=Path('distill2_body_REFERENCE.py').read_text()
def rep(old,new,count=1):
    global src
    n=src.count(old)
    if n!=count:raise SystemExit(f'expected {count} hit(s), got {n}: {old[:120]!r}')
    src=src.replace(old,new)
# --- lineage + freeze helpers (constants themselves live in distill3_config.py)
rep("DISTILL1_PREREG='8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb'\nD8_LAYER_MAP=[0,3,6,9,13,16,19,23]\n",
    "DISTILL1_PREREG='8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb'\nDISTILL2_PREREG='b1020b626539eb8b4c0b281f1fecea95cff067578d07e74d164f2264d5710368'\nD8_LAYER_MAP=[0,3,6,9,13,16,19,23]\n"
    "def frozen_param_name(n):\n"
    " return n.startswith('tok_emb.') or n.startswith('lm_head.') or n.startswith('pos_emb.') or (n.startswith('blocks.') and int(n.split('.')[1])<FREEZE_BLOCKS)\n"
    "def apply_freeze(m,expected):\n"
    " seen=set();snap={};n_fr=0;n_tr=0\n"
    " for n,p in m.named_parameters():\n"
    "  if id(p) in seen:\n"
    "   if frozen_param_name(n):require(p.requires_grad is False,'tied frozen param left trainable: '+n)\n"
    "   continue\n"
    "  seen.add(id(p))\n"
    "  if frozen_param_name(n):\n"
    "   p.requires_grad=False;snap[n]=p.detach().cpu().contiguous().clone();n_fr+=p.numel()\n"
    "  else:\n"
    "   p.requires_grad=True;n_tr+=p.numel()\n"
    " require(n_fr==EXPECTED_FROZEN_PARAMS and n_tr==EXPECTED_TRAINABLE_PARAMS,'freeze split counts')\n"
    " require(count_parameters(m,True)==EXPECTED_TRAINABLE_PARAMS and count_parameters(m,False)==expected,'trainable/total after freeze')\n"
    " return snap\n"
    "def assert_frozen(m,snap,tag):\n"
    " for n,p in m.named_parameters():\n"
    "  if n in snap:require(torch.equal(p.detach().cpu(),snap[n]),'frozen weight changed ('+tag+'): '+n)\n")
# --- summary / recipe
rep("summary={'status':'initializing','stage':'distill2','training_enabled':RUN_TRAINING,'local_smoke':LOCAL,'prereg_sha256':PREREG_SHA,'init_checkpoint_sha256':D8_INIT_SHA,'voice_items_sha256':VOICE_ITEMS_SHA,",
    "summary={'status':'initializing','stage':'distill3','training_enabled':RUN_TRAINING,'local_smoke':LOCAL,'prereg_sha256':PREREG_SHA,'init_checkpoint_sha256':D8_INIT_SHA,'voice_items_sha256':VOICE_ITEMS_SHA,")
rep("  'init':'DISTILL-1 D8 best checkpoint (step 3500, sha '+D8_INIT_SHA+')','lr':LR,'lr_floor_frac':LR_FLOOR_FRAC,'warmup_steps':WARMUP_STEPS,'lr_schedule':'linear warmup then cosine over the WALL-CLOCK train cap to the floor',\n"
    "  'weight_decay':WEIGHT_DECAY,'micro':MICRO,'groups_r1':GROUPS_R1,'groups_r2':GROUPS_R2,'ctx':CTX,'eval_every':EVAL_EVERY,'patience':PATIENCE,\n"
    "  'loss':'[sum_src W_CE[src]*CE_src + W_KLA[src]*KLA_src]/n_assist + [sum_src W_KLP[src]*KLP_src]/n_prompt, T=1, KL(teacher||student)','w_ce':W_CE,'w_kla':W_KLA,'w_klp':W_KLP,'kl_temp':KL_TEMP,\n"
    "  'replay':'round-1 = 50% of every optimizer step (2 of 4 micro-batches), separate shuffled pools','selection':'0.3*r2_val_ce(all 1860) + 0.7*r1_val_ce(all 697)','r1_val_slack':R1_VAL_SLACK,'hours':HOURS},'auto_deploy':False,'students':{}}",
    "  'init':'DISTILL-2 D8 best checkpoint (step 7500, sha '+D8_INIT_SHA+')','lr':LR,'lr_floor_frac':LR_FLOOR_FRAC,'warmup_steps':WARMUP_STEPS,'lr_schedule':'linear warmup then cosine over the WALL-CLOCK train cap to the floor',\n"
    "  'weight_decay':WEIGHT_DECAY,'micro':MICRO,'groups_r1':GROUPS_R1,'groups_r2':GROUPS_R2,'ctx':CTX,'eval_every':EVAL_EVERY,'patience':PATIENCE,\n"
    "  'loss':'[sum_src W_CE[src]*CE_src + W_KLA[src]*KLA_src]/n_assist + [sum_src W_KLP[src]*KLP_src]/n_prompt, T=1, KL(teacher||student)','w_ce':W_CE,'w_kla':W_KLA,'w_klp':W_KLP,'kl_temp':KL_TEMP,\n"
    "  'replay':'round-1 = 50% of every optimizer step (2 of 4 micro-batches), separate shuffled pools','selection':'0.3*r2_val_ce(all 1860) + 0.7*r1_val_ce(all 697)','r1_val_slack':R1_VAL_SLACK,'hours':HOURS,\n"
    "  'freeze':'tok_emb (tied lm_head) + pos_emb + student blocks 0..'+str(FREEZE_BLOCKS-1)+' (teacher layers 0,3,6,9); no LoRA','frozen_params':EXPECTED_FROZEN_PARAMS,'trainable_params':EXPECTED_TRAINABLE_PARAMS,'lora_on_frozen':False},'auto_deploy':False,'students':{}}")
# --- student init: DISTILL-2 D8 checkpoint, then freeze lower half
rep("   require(name=='D8' and layer_map==D8_LAYER_MAP,'DISTILL-2 trains D8 only')\n"
    "   ip=[p for p in INPUT_ROOT.rglob('student_D8_best.pt') if sha(p)==D8_INIT_SHA];require(len(ip)==1,'attach exactly ONE DISTILL-1 output with student_D8_best.pt sha '+D8_INIT_SHA)\n"
    "   ick=torch.load(ip[0],map_location='cpu',weights_only=True)\n"
    "   require(ick['stage']=='distill1' and ick['student']=='D8' and list(ick['layer_map'])==D8_LAYER_MAP and ick['step']==D8_INIT_STEP and ick['prereg_sha256']==DISTILL1_PREREG,'init is not the DISTILL-1 D8 best checkpoint')\n"
    "   require(ick['teacher']=={'sft800_sha256':SFT800_SHA,'sft3_adapter_sha256':SFT3_ADAPTER_SHA} and ick['tokenizer_sha256']==EXPECTED_TOK and ick['meta']['arch']==dict(EXPECTED_ARCH,n_layers=8),'init lineage/arch mismatch')\n"
    "   torch.manual_seed(SEED);arch=dict(ick['meta']['arch']);model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=False,**arch);model.load_state_dict(ick['model'],strict=True)\n"
    "   require(model.lm_head.weight.data_ptr()==model.tok_emb.weight.data_ptr() and count_parameters(model,False)==expected,'init param count / tie');summary['init_checkpoint']={'path':str(ip[0]),'step':ick['step'],'distill1_val':ick['metrics']};del ick;model.to(dev).train()\n",
    "   require(name=='D8' and layer_map==D8_LAYER_MAP,'DISTILL-3 trains D8 only')\n"
    "   ip=[p for p in INPUT_ROOT.rglob('student_D8_best.pt') if sha(p)==D8_INIT_SHA];require(len(ip)==1,'attach exactly ONE DISTILL-2 output with student_D8_best.pt sha '+D8_INIT_SHA)\n"
    "   ick=torch.load(ip[0],map_location='cpu',weights_only=True)\n"
    "   require(ick['stage']=='distill2' and ick['student']=='D8' and list(ick['layer_map'])==D8_LAYER_MAP and ick['step']==D8_INIT_STEP and ick['prereg_sha256']==DISTILL2_PREREG,'init is not the DISTILL-2 D8 best checkpoint')\n"
    "   require(ick.get('init_checkpoint_sha256')==DISTILL1_D8_SHA,'init is not in the DISTILL-1 -> DISTILL-2 lineage')\n"
    "   require(ick['teacher']=={'sft800_sha256':SFT800_SHA,'sft3_adapter_sha256':SFT3_ADAPTER_SHA} and ick['tokenizer_sha256']==EXPECTED_TOK and ick['meta']['arch']==dict(EXPECTED_ARCH,n_layers=8),'init lineage/arch mismatch')\n"
    "   torch.manual_seed(SEED);arch=dict(ick['meta']['arch']);model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=False,**arch);model.load_state_dict(ick['model'],strict=True)\n"
    "   require(model.lm_head.weight.data_ptr()==model.tok_emb.weight.data_ptr() and count_parameters(model,False)==expected,'init param count / tie');summary['init_checkpoint']={'path':str(ip[0]),'step':ick['step'],'distill2_val':ick['metrics']};del ick\n"
    "   frozen_snap=apply_freeze(model,expected);model.to(dev).train()\n")
rep("""'stage':'distill2','student':name,'layer_map':layer_map,'step':step,'init_checkpoint_sha256':D8_INIT_SHA,""",
    """'stage':'distill3','student':name,'layer_map':layer_map,'step':step,'init_checkpoint_sha256':D8_INIT_SHA,'freeze':{'blocks':list(range(FREEZE_BLOCKS)),'embeddings':['tok_emb','pos_emb'],'tied_lm_head':True,'frozen_params':EXPECTED_FROZEN_PARAMS,'trainable_params':EXPECTED_TRAINABLE_PARAMS,'lora_on_frozen':False},""")
# --- save verifies frozen weights; optimizer and grad-clip see trainable params only
rep("    tmp=Path(str(ckpath)+'.tmp');torch.save(blob(step,metrics),tmp);chk=torch.load(tmp,map_location='cpu',weights_only=True);require(chk['student']==name and chk['prereg_sha256']==PREREG_SHA,'save verify');del chk;os.replace(tmp,ckpath)\n",
    "    assert_frozen(model,frozen_snap,'save-'+str(step));tmp=Path(str(ckpath)+'.tmp');torch.save(blob(step,metrics),tmp);chk=torch.load(tmp,map_location='cpu',weights_only=True);require(chk['student']==name and chk['prereg_sha256']==PREREG_SHA and chk['stage']=='distill3','save verify');del chk;os.replace(tmp,ckpath)\n")
rep("   opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=WEIGHT_DECAY);scaler=torch.amp.GradScaler(dev.type,enabled=dev.type=='cuda')\n",
    "   trainable=[p for p in model.parameters() if p.requires_grad];require(sum(p.numel() for p in trainable)==EXPECTED_TRAINABLE_PARAMS,'optimizer trainable count')\n"
    "   opt=torch.optim.AdamW(trainable,lr=LR,betas=(.9,.95),weight_decay=WEIGHT_DECAY);scaler=torch.amp.GradScaler(dev.type,enabled=dev.type=='cuda')\n")
rep("   sel=lambda mm:SEL_W_R2*mm['r2_val_ce']+SEL_W_R1*mm['r1_val_ce']  # DISTILL-2 selection (E2 is the binding gate)\n",
    "   sel=lambda mm:SEL_W_R2*mm['r2_val_ce']+SEL_W_R1*mm['r1_val_ce']  # DISTILL-3 selection (E2 is the binding gate)\n")
rep("    scaler.unscale_(opt);gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));scaler.step(opt);scaler.update();step+=1\n",
    "    scaler.unscale_(opt);gn=float(torch.nn.utils.clip_grad_norm_(trainable,1.));scaler.step(opt);scaler.update();step+=1\n")
# after the train loop, confirm frozen weights before discarding the live model
rep("   mt=val_metrics(model,dev)\n"
    "   if sel(mt)<best-1e-4 or LOCAL:best=sel(mt);best_step=step;save(step,mt)\n"
    "   require(not LOCAL or step<=2,'CPU smoke may take at most 2 steps');train_s=time.monotonic()-t0;del opt,scaler,model;gc.collect()\n",
    "   mt=val_metrics(model,dev)\n"
    "   if sel(mt)<best-1e-4 or LOCAL:best=sel(mt);best_step=step;save(step,mt)\n"
    "   assert_frozen(model,frozen_snap,'end-of-train')\n"
    "   require(not LOCAL or step<=2,'CPU smoke may take at most 2 steps');train_s=time.monotonic()-t0;del opt,scaler,model,trainable;gc.collect()\n")
# reload must still match the frozen snapshot
rep("   ck=torch.load(ckpath,map_location='cpu',weights_only=True);sm=JarvisTransformer(vocab_size=16000,attn='plain',**ck['meta']['arch']);sm.load_state_dict(ck['model'],strict=True);sm.to(dev).eval()\n"
    "   require(count_parameters(sm,False)==expected and ck['step']==best_step,'reloaded student differs')\n",
    "   ck=torch.load(ckpath,map_location='cpu',weights_only=True);sm=JarvisTransformer(vocab_size=16000,attn='plain',**ck['meta']['arch']);sm.load_state_dict(ck['model'],strict=True);sm.to(dev).eval()\n"
    "   require(count_parameters(sm,False)==expected and ck['step']==best_step and ck['stage']=='distill3','reloaded student differs')\n"
    "   require(sm.lm_head.weight.data_ptr()==sm.tok_emb.weight.data_ptr(),'reloaded head untied');assert_frozen(sm,frozen_snap,'reload')\n")
rep("   st={'status':'trained','stop_reason':stop,'steps':step,'r1_epochs':pools['r1'][4]+pools['r1'][3]/len(pools['r1'][2]),'r2_epochs':pools['r2'][4]+pools['r2'][3]/len(pools['r2'][2]),'train_cap_effective_s':cap_eff,",
    "   st={'status':'trained','stop_reason':stop,'steps':step,'r1_epochs':pools['r1'][4]+pools['r1'][3]/len(pools['r1'][2]),'r2_epochs':pools['r2'][4]+pools['r2'][3]/len(pools['r2'][2]),'train_cap_effective_s':cap_eff,'frozen_params':EXPECTED_FROZEN_PARAMS,'trainable_params':EXPECTED_TRAINABLE_PARAMS,'freeze_blocks':list(range(FREEZE_BLOCKS)),")
Path('distill3_body.py').write_text(src);print('ok',len(src))
