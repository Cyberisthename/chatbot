"""Derive distill4_body.py from the unchanged DISTILL-2 body by exact, asserted replacements (keeps the DISTILL-2 recipe; init is a fresh depth-pruned teacher copy like DISTILL-1)."""
from pathlib import Path
src=Path('distill2_body_REFERENCE.py').read_text()
def rep(old,new,count=1):
    global src
    n=src.count(old)
    if n!=count:raise SystemExit(f'expected {count} hit(s), got {n}: {old[:120]!r}')
    src=src.replace(old,new)
rep("DISTILL1_PREREG='8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb'\nD8_LAYER_MAP=[0,3,6,9,13,16,19,23]\n",
    "D12_LAYER_MAP=[0,2,4,6,8,10,13,15,17,19,21,23]\n")
rep("require(PREREG_SHA!='__PREREG_SHA_FILLED_BY_BUILD__' and len(PREREG_SHA)==64,'prereg sha not pinned');require(len(D8_INIT_SHA)==64,'init sha not pinned')",
    "require(PREREG_SHA!='__PREREG_SHA_FILLED_BY_BUILD__' and len(PREREG_SHA)==64,'prereg sha not pinned')")
rep("summary={'status':'initializing','stage':'distill2','training_enabled':RUN_TRAINING,'local_smoke':LOCAL,'prereg_sha256':PREREG_SHA,'init_checkpoint_sha256':D8_INIT_SHA,'voice_items_sha256':VOICE_ITEMS_SHA,",
    "summary={'status':'initializing','stage':'distill4','training_enabled':RUN_TRAINING,'local_smoke':LOCAL,'prereg_sha256':PREREG_SHA,'voice_items_sha256':VOICE_ITEMS_SHA,")
rep("  'init':'DISTILL-1 D8 best checkpoint (step 3500, sha '+D8_INIT_SHA+')','lr':LR,",
    "  'init':'depth-pruned SFT3 teacher copy, D12 layers '+str(D12_LAYER_MAP),'lr':LR,")
rep("   require(name=='D8' and layer_map==D8_LAYER_MAP,'DISTILL-2 trains D8 only')\n"
    "   ip=[p for p in INPUT_ROOT.rglob('student_D8_best.pt') if sha(p)==D8_INIT_SHA];require(len(ip)==1,'attach exactly ONE DISTILL-1 output with student_D8_best.pt sha '+D8_INIT_SHA)\n"
    "   ick=torch.load(ip[0],map_location='cpu',weights_only=True)\n"
    "   require(ick['stage']=='distill1' and ick['student']=='D8' and list(ick['layer_map'])==D8_LAYER_MAP and ick['step']==D8_INIT_STEP and ick['prereg_sha256']==DISTILL1_PREREG,'init is not the DISTILL-1 D8 best checkpoint')\n"
    "   require(ick['teacher']=={'sft800_sha256':SFT800_SHA,'sft3_adapter_sha256':SFT3_ADAPTER_SHA} and ick['tokenizer_sha256']==EXPECTED_TOK and ick['meta']['arch']==dict(EXPECTED_ARCH,n_layers=8),'init lineage/arch mismatch')\n"
    "   torch.manual_seed(SEED);arch=dict(ick['meta']['arch']);model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=False,**arch);model.load_state_dict(ick['model'],strict=True)\n"
    "   require(model.lm_head.weight.data_ptr()==model.tok_emb.weight.data_ptr() and count_parameters(model,False)==expected,'init param count / tie');summary['init_checkpoint']={'path':str(ip[0]),'step':ick['step'],'distill1_val':ick['metrics']};del ick;model.to(dev).train()\n",
    "   require(name=='D12' and layer_map==D12_LAYER_MAP,'DISTILL-4 trains D12 only')\n"
    "   torch.manual_seed(SEED);model,arch=build_student(merged,layer_map,expected);model.to(dev).train()\n")
rep("'stage':'distill2','student':name,'layer_map':layer_map,'step':step,'init_checkpoint_sha256':D8_INIT_SHA,",
    "'stage':'distill4','student':name,'layer_map':layer_map,'step':step,")
rep("    tmp=Path(str(ckpath)+'.tmp');torch.save(blob(step,metrics),tmp);chk=torch.load(tmp,map_location='cpu',weights_only=True);require(chk['student']==name and chk['prereg_sha256']==PREREG_SHA,'save verify');del chk;os.replace(tmp,ckpath)\n",
    "    tmp=Path(str(ckpath)+'.tmp');torch.save(blob(step,metrics),tmp);chk=torch.load(tmp,map_location='cpu',weights_only=True);require(chk['student']==name and chk['prereg_sha256']==PREREG_SHA and chk['stage']=='distill4' and list(chk['layer_map'])==D12_LAYER_MAP,'save verify');del chk;os.replace(tmp,ckpath)\n")
rep("   sel=lambda mm:SEL_W_R2*mm['r2_val_ce']+SEL_W_R1*mm['r1_val_ce']  # DISTILL-2 selection (E2 is the binding gate)\n",
    "   sel=lambda mm:SEL_W_R2*mm['r2_val_ce']+SEL_W_R1*mm['r1_val_ce']  # DISTILL-4 selection (E2 is the binding gate)\n")
rep("   require(count_parameters(sm,False)==expected and ck['step']==best_step,'reloaded student differs')\n",
    "   require(count_parameters(sm,False)==expected and ck['step']==best_step and ck['stage']=='distill4' and list(ck['layer_map'])==D12_LAYER_MAP and sm.lm_head.weight.data_ptr()==sm.tok_emb.weight.data_ptr() and ck['meta']['arch']['n_layers']==12,'reloaded student differs')\n")
Path('distill4_body.py').write_text(src);print('ok',len(src))
