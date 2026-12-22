EXPECTED_ARCH={'d_model':1024,'n_layers':24,'n_heads':16,'d_ff':4096,'max_seq_len':512}
EXPECTED_TOK='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
SFT800_SHA='7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623'
SFT3_ADAPTER_SHA='788cf98c15266958fbb8658a0e08a7aaade589814d8853d4a214688f8538f1e7'
EXPECTED_SFT2_MANIFEST='9afc6b41176da813c63f2b64af35322a396dc5be6fd88fe7b09b9322c9d1780c'
ROUND1_MANIFEST='b76a0779d152bb00f8413ba7dd3f6dffa93161bdccb72d32b4afdfbe050fb637'
R1_UNPACKED={'examples.jsonl.gz':'e83ca4fc147574bc57864c63707366587d217bd96f5e923a4f48eaa9c1a438d8'}
LEGACY_VAL='3a3925d9e38633fc487adef36a808a99084bacbcf63556b1a1d2a07f1a2597bb'
FAIR='6119550b3841e4272912f4a664a1545e5396e1eb659de38abf8d67e1cda78e10';PROMPTS='851dd171e836a82d74930bf1348ae08a4797f729d8023cddca59997b3259c34a'
EXPECTED_BASE_PARAMS=319121408
DISTILL1_PREREG='8ae6de9b78474890d2815ee4a444fe9f7646d5d5954a633f439f4c4cea2643cb'
DISTILL2_PREREG='b1020b626539eb8b4c0b281f1fecea95cff067578d07e74d164f2264d5710368'
D8_LAYER_MAP=[0,3,6,9,13,16,19,23]
def frozen_param_name(n):
 return n.startswith('tok_emb.') or n.startswith('lm_head.') or n.startswith('pos_emb.') or (n.startswith('blocks.') and int(n.split('.')[1])<FREEZE_BLOCKS)
def apply_freeze(m,expected):
 seen=set();snap={};n_fr=0;n_tr=0
 for n,p in m.named_parameters():
  if id(p) in seen:
   if frozen_param_name(n):require(p.requires_grad is False,'tied frozen param left trainable: '+n)
   continue
  seen.add(id(p))
  if frozen_param_name(n):
   p.requires_grad=False;snap[n]=p.detach().cpu().contiguous().clone();n_fr+=p.numel()
  else:
   p.requires_grad=True;n_tr+=p.numel()
 require(n_fr==EXPECTED_FROZEN_PARAMS and n_tr==EXPECTED_TRAINABLE_PARAMS,'freeze split counts')
 require(count_parameters(m,True)==EXPECTED_TRAINABLE_PARAMS and count_parameters(m,False)==expected,'trainable/total after freeze')
 return snap
def assert_frozen(m,snap,tag):
 for n,p in m.named_parameters():
  if n in snap:require(torch.equal(p.detach().cpu(),snap[n]),'frozen weight changed ('+tag+'): '+n)
OUTPUT.mkdir(parents=True,exist_ok=True)
require(PREREG_SHA!='__PREREG_SHA_FILLED_BY_BUILD__' and len(PREREG_SHA)==64,'prereg sha not pinned');require(len(D8_INIT_SHA)==64,'init sha not pinned')
require(hashlib.sha256(VOICE_ITEMS_JSON.encode()).hexdigest()==VOICE_ITEMS_SHA,'embedded voice items differ from the frozen file')
VOICE_ITEMS=json.loads(VOICE_ITEMS_JSON)['items'];require(len(VOICE_ITEMS)==80,'voice item count')
LOCAL=LOCAL_CPU_PREFLIGHT
summary={'status':'initializing','stage':'distill3','training_enabled':RUN_TRAINING,'local_smoke':LOCAL,'prereg_sha256':PREREG_SHA,'init_checkpoint_sha256':D8_INIT_SHA,'voice_items_sha256':VOICE_ITEMS_SHA,
 'start_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'versions':{'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version()},
 'recipe':{'teacher':'SFT-800 + SFT3 LoRA (unmerged, frozen)','students':[{'name':n,'layer_map':l,'train_cap_s':c,'expected_params':p} for n,l,c,p in STUDENTS],
  'init':'DISTILL-2 D8 best checkpoint (step 7500, sha '+D8_INIT_SHA+')','lr':LR,'lr_floor_frac':LR_FLOOR_FRAC,'warmup_steps':WARMUP_STEPS,'lr_schedule':'linear warmup then cosine over the WALL-CLOCK train cap to the floor',
  'weight_decay':WEIGHT_DECAY,'micro':MICRO,'groups_r1':GROUPS_R1,'groups_r2':GROUPS_R2,'ctx':CTX,'eval_every':EVAL_EVERY,'patience':PATIENCE,
  'loss':'[sum_src W_CE[src]*CE_src + W_KLA[src]*KLA_src]/n_assist + [sum_src W_KLP[src]*KLP_src]/n_prompt, T=1, KL(teacher||student)','w_ce':W_CE,'w_kla':W_KLA,'w_klp':W_KLP,'kl_temp':KL_TEMP,
  'replay':'round-1 = 50% of every optimizer step (2 of 4 micro-batches), separate shuffled pools','selection':'0.3*r2_val_ce(all 1860) + 0.7*r1_val_ce(all 697)','r1_val_slack':R1_VAL_SLACK,'hours':HOURS,
  'freeze':'tok_emb (tied lm_head) + pos_emb + student blocks 0..'+str(FREEZE_BLOCKS-1)+' (teacher layers 0,3,6,9); no LoRA','frozen_params':EXPECTED_FROZEN_PARAMS,'trainable_params':EXPECTED_TRAINABLE_PARAMS,'lora_on_frozen':False},'auto_deploy':False,'students':{}}
STOPW=set("a an the and or but if then so because as of to in on at by for with from about into is are was were be been am do does did have has had will would can could should i me my you your we our it its they them this that what which who when where why how not no yes very really just too also oh well ok okay".split())
def cwords(s):import re as _re;return {w for w in _re.findall(r"[a-z][a-z']+",s.lower()) if w not in STOPW and len(w)>2}
def row_lengths(a):
 nz=(a!=0);return np.where(nz.any(1),a.shape[1]-np.argmax(nz[:,::-1],axis=1),0)
def trimmed_batch(ids,masks,index,device):
 """Rows padded with 0 after EOS; trim to the longest real row (trailing pad only, causal => identical logits on real positions)."""
 a=np.array(ids[index],dtype=np.int64);m=np.array(masks[index],dtype=np.bool_);L=int(row_lengths(a).max());require(L>=2,'empty row')
 lens=row_lengths(a);a=a[:,:L];m=m[:,:L]
 real_next=(np.arange(1,L)[None,:]<lens[:,None])
 x=torch.from_numpy(a[:,:-1].copy()).to(device)
 y=torch.from_numpy(np.where(m[:,1:],a[:,1:],-100).copy()).to(device)
 pm=torch.from_numpy((real_next&~m[:,1:]).copy()).to(device)
 require(bool((y!=-100).any()),'batch has no assistant targets');return x,y,pm
def kl_positions(s_logits,t_logits,T):
 s=F.log_softmax(s_logits.float()/T,dim=-1);t=F.softmax(t_logits.float()/T,dim=-1)
 return F.kl_div(s,t,reduction='none').sum(-1)*(T*T)  # [B,S] = sum_v p_t (log p_t - log p_s)
@torch.no_grad()
def assistant_ce(model,ids,masks,device,rows):
 model.eval();nll=0.;nt=0;rows=np.asarray(rows)
 for i in range(0,len(rows),8):
  x,y,_=trimmed_batch(ids,masks,np.sort(rows[i:i+8]),device)
  with amp(device):logits,_=model(x)
  nll+=float(F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum'));nt+=int((y!=-100).sum())
 return nll/max(1,nt)
def gen_greedy(model,prompt_ids,device,max_new):
 x=torch.tensor([prompt_ids[-CTX:]],device=device);out=[]
 with torch.inference_mode(),amp(device):
  for _ in range(max_new):
   logits,_=model(x[:,-CTX:]);nxt=int(logits[:,-1,:].float().argmax())
   if nxt==1:break
   out.append(nxt);x=torch.cat([x,torch.tensor([[nxt]],device=device)],1)
 return out
def grounded_probe(model,tok,rows,device,n=200):
 """Same rule as the SFT2/SFT3 probe (EVAL ONLY): greedy reply, unsupported if >20% content words are not in FACTS+USER."""
 model.eval();bad=0;tot=0;exact=0;empty=0;k=0
 for r in rows[:n]:
  out=tok.decode(gen_greedy(model,[1]+tok.encode(r['prefix']).ids,device,48)).split('\n')[0].strip();k+=1
  if not out:empty+=1;continue
  w=cwords(out);extra=w-cwords(r['facts']+' '+r['question']);tot+=1;bad+=bool(len(extra)>.2*max(1,len(w)));exact+=out.lower()==r['facts'].strip().lower()
 return {'probe_examples':k,'probe_empty':empty,'probe_unsupported_rate':bad/max(1,tot),'probe_exact_copy_rate':exact/max(1,tot)}
def voice_generations(model,tok,device,items,max_new=32):
 model.eval();return {it['id']:tok.decode(gen_greedy(model,[1]+tok.encode(it['prefix']).ids,device,max_new)).split('\n')[0].strip() for it in items}
def merged_teacher_state(base_sd,adapter,scaling):
 sd=dict(base_sd)  # new tensors only for LoRA-touched weights (no in-place edits)
 for k,A in adapter.items():
  if not k.endswith('lora_A'):continue
  stem=k[:-len('.lora_A')];B=adapter[stem+'.lora_B'];wk=stem+'.weight';require(wk in sd,'adapter key without base weight '+wk)
  sd[wk]=sd[wk]+scaling*(B.float()@A.float())
 return sd
def student_state(merged,layer_map):
 out={}
 for k,v in merged.items():
  if k.startswith('blocks.'):
   old=int(k.split('.')[1])
   if old in layer_map:out['blocks.'+str(layer_map.index(old))+'.'+k.split('.',2)[2]]=v
  else:out[k]=v
 return out
def build_student(merged,layer_map,expected):
 arch=dict(EXPECTED_ARCH,n_layers=len(layer_map));m=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=False,**arch)
 sd=student_state(merged,layer_map);m.load_state_dict(sd,strict=True)
 require(m.lm_head.weight.data_ptr()==m.tok_emb.weight.data_ptr(),'lm_head must stay tied');require(expected is None or count_parameters(m,False)==expected,'student parameter count mismatch')
 return m,arch
def main():
 import gzip
 require(not RUN_TRAINING or not LOCAL,'CPU mode is smoke-only')
 require(LOCAL or torch.cuda.is_available(),'CUDA unavailable; never silently train on CPU')
 dev=torch.device('cpu' if LOCAL else 'cuda:0');tdev=dev;torch.set_num_threads(2 if LOCAL else 4)
 if dev.type=='cuda':
  require('T4' in torch.cuda.get_device_name(0),'T4 recipe requires inspection on different hardware');summary['cuda_devices']=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
  if torch.cuda.device_count()>=2:tdev=torch.device('cuda:1')
 summary['recipe'].update(student_device=str(dev),teacher_device=str(tdev))
 global_deadline=START_WALL+HOURS*3600
 # ---- teacher: the completed SFT3 notebook OUTPUT
 cands=[]
 for p in INPUT_ROOT.rglob('train_summary.json'):
  try:d=json.loads(p.read_text())
  except Exception:continue
  if d.get('stage')=='human_sft3' and d.get('status')=='complete' and d.get('best_adapter_sha256')==SFT3_ADAPTER_SHA:cands.append((p,d))
 require(len(cands)==1,'attach exactly ONE completed SFT3 notebook output (lanneryen/jarvis-medium-human-sft3 v1)')
 s3path,s3sum=cands[0];base=s3path.parent
 require(s3sum['gates']['passed'] is True and s3sum['best_is_new'] is True,'SFT3 output did not pass its own gates')
 require(sha(base/'adapter_best.pt')==SFT3_ADAPTER_SHA,'SFT3 adapter hash');require(sha(base/'sft800_base.pt')==SFT800_SHA,'SFT-800 base hash')
 tokpath=base/'tokenizer.json';require(sha(tokpath)==EXPECTED_TOK,'wrong tokenizer');fairpath=base/'fair_corpus.jsonl';require(sha(fairpath)==FAIR,'wrong fair corpus');require(sha(base/'frozen_prompts.json')==PROMPTS,'prompt set differs')
 tok=Tokenizer.from_file(str(tokpath))
 m2=[p for p in INPUT_ROOT.rglob('SFT2_MANIFEST.json') if (p.parent/'train_ids.npy').exists()];require(len(m2)==1,'attach exactly one jarvis-human-sft2 dataset')
 require(sha(m2[0])==EXPECTED_SFT2_MANIFEST,'SFT2 dataset revision differs');mf2=json.loads(m2[0].read_text());d2=m2[0].parent
 require(mf2['no_external_model_used'] and mf2['persona_examples_included']==0 and mf2['tokenizer_sha256']==EXPECTED_TOK and mf2['round1_manifest_sha256']==ROUND1_MANIFEST,'unexpected round-2 manifest')
 m1=[p for p in INPUT_ROOT.rglob('SFT_MANIFEST.json') if (p.parent/'train_ids.npy').exists() and sha(p)==ROUND1_MANIFEST];require(len(m1)==1,'attach the unchanged lanneryen/jarvis-human-sft dataset')
 mf1=json.loads(m1[0].read_text());d1=m1[0].parent
 def verify(mf,data):
  for f in mf['files']:
   p=data/f['file']
   if f['file'].endswith('.jsonl.gz') and not p.exists():
    p=data/f['file'][:-3];want=f.get('unpacked_sha256') or R1_UNPACKED.get(f['file']);require(p.exists() and want and sha(p)==want,'input hash mismatch (unpacked): '+f['file']);continue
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
 def opener(data,name):
  p=data/name;return gzip.open(p,'rt') if p.exists() else open(data/name[:-3],'rt')
 idx={'train':0,'val':0,'test':0};audited=0;rows2={'train':[],'val':[],'test':[]}
 ALLOWED={'oasst2':'Apache-2.0','topicalchat':'CDLA-Sharing-1.0','wow':'CC-BY-4.0','ed':'CC-BY-4.0'}
 with opener(d2,'examples.jsonl.gz') as f:
  for line in f:
   r=json.loads(line);require(r['human_target'] is True,'nonhuman target record');require(r['source'] in ALLOWED and r['license'].startswith(ALLOWED[r['source']]),'unknown source/license')
   if r['source']=='oasst2':require(r['provenance']['synthetic'] is False and not r['provenance']['model_name'] and r['provenance']['human_ancestor_ids'],'unverified OASST2 ancestry')
   s=r['split'];i=idx[s];idx[s]+=1;ids,m=A2[s];target=ids[i][m[i]].tolist()
   require(target[-1]==1 and tok.decode(target[:-1])==r['answer'] and hashlib.sha256(r['answer'].encode()).hexdigest()==r['target_sha256'],'assistant labels do not match the human target')
   rows2[s].append({'category':r['category'],'prefix':r['prefix'],'facts':r['facts'],'question':r['question']});audited+=1
 require(all(idx[k]==len(A2[k][0]) for k in idx),'audit row counts differ')
 r1src={'train':[],'val':[],'test':[]};i1={'train':0,'val':0,'test':0}
 with opener(d1,'examples.jsonl.gz') as f:
  for line in f:
   r=json.loads(line);s=r['split'];i=i1[s];i1[s]+=1;ids,m=A1[s];target=ids[i][m[i]].tolist()
   require(target[-1]==1 and tok.decode(target[:-1])==r['answer'],'round-1 labels do not match the human target');r1src[s].append(r['source'])
 require(all(i1[k]==len(A1[k][0]) for k in i1),'round-1 row counts differ')
 # eval items must not occur as training questions
 trainq={r['question'].strip().lower() for r in rows2['train']}
 require(not any(it['user'].strip().lower() in trainq for it in VOICE_ITEMS),'voice eval item overlaps a training question')
 r2tr_ids,r2tr_mask=np.asarray(A2['train'][0]),np.asarray(A2['train'][1]);r1tr_ids,r1tr_mask=np.asarray(A1['train'][0]),np.asarray(A1['train'][1])
 trainids=r2tr_ids  # LOCAL smoke row picker only
 v2ids,v2mask=A2['val'];v1ids,v1mask=A1['val'];t2ids,t2mask=A2['test'];t1ids,t1mask=A1['test']
 val=np.load(matching_input('val_tokens.npy',LEGACY_VAL),mmap_mode='r');require(val.shape==(3999745,) and val.dtype==np.uint16,'legacy val differs')
 corpus=[json.loads(l) for l in fairpath.read_text().splitlines()]
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 if dev.type=='cuda':torch.cuda.manual_seed_all(SEED)
 # ---- teacher (unmerged LoRA on frozen SFT-800)
 ck=torch.load(base/'sft800_base.pt',map_location='cpu',weights_only=True,mmap=True)
 require(ck['meta']['arch']==EXPECTED_ARCH and ck['meta']['attn']=='plain' and ck['meta']['vocab_size']==16000 and ck['stage']=='human_sft' and ck['step']==800,'base is not SFT-800')
 base_sd={k:v.float() for k,v in ck['model'].items()};del ck
 ad=torch.load(base/'adapter_best.pt',map_location='cpu',weights_only=False)
 require(ad['step']==915 and ad['source_sha256']==SFT800_SHA and ad['merged'] is False and ad['lora']['r']==16 and ad['lora']['alpha']==32,'adapter is not the SFT3 step-915 artifact')
 adapter={k:v.float() for k,v in ad['adapter'].items()};scaling=float(ad['lora']['scaling']);require(scaling==2.0,'scaling');del ad
 teacher=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=False,**EXPECTED_ARCH);teacher.load_state_dict(base_sd,strict=True)
 require(count_parameters(teacher,False)==EXPECTED_BASE_PARAMS,'teacher base count')
 apply_lora(teacher,dropout=0.0);load_adapter_state(teacher,adapter);require(count_parameters(teacher,True)==EXPECTED_LORA_PARAMS,'teacher LoRA count')
 for p in teacher.parameters():p.requires_grad=False
 teacher.to(tdev).eval()
 merged=merged_teacher_state(base_sd,adapter,scaling);del base_sd;gc.collect()
 # identity check: 24-layer "student" from the merged copy reproduces the unmerged teacher
 x0,_,_=trimmed_batch(v2ids,v2mask,np.arange(2),dev)
 ident,_=build_student(merged,list(range(24)),EXPECTED_BASE_PARAMS);ident.to(dev).eval()
 with torch.no_grad():
  a,_=ident(x0)
  set_lora_enabled(teacher,True);b,_=teacher(x0.to(tdev))
 ident_diff=float((a.float()-b.float().to(dev)).abs().max());del ident,a,b;gc.collect()
 require(ident_diff<1e-3,f'merged identity student != unmerged teacher ({ident_diff})')
 summary['identity_max_abs_logit_diff']=ident_diff
 lim=4 if LOCAL else 10**9  # DISTILL-2: ALL val rows (r2 1860, r1 697); test subsets below unchanged from DISTILL-1
 rr=np.random.default_rng(SEED)
 def val_metrics(m,d):
  return {'r2_val_ce':assistant_ce(m,v2ids,v2mask,d,np.arange(min(lim,len(v2ids)))),'r1_val_ce':assistant_ce(m,v1ids,v1mask,d,np.arange(min(lim,len(v1ids))))}
 wow_rows=[r for r in rows2['test'] if r['category']=='wow_grounded'];cats=sorted({r['category'] for r in rows2['test']})
 def final_metrics(m,d):
  out=val_metrics(m,d)
  out['r2_test_ce_all']=assistant_ce(m,t2ids,t2mask,d,np.arange(min(4 if LOCAL else 4000,len(t2ids))))
  out['r1_test_ce']=assistant_ce(m,t1ids,t1mask,d,np.arange(min(4 if LOCAL else 512,len(t1ids))))
  if not LOCAL:
   for s in sorted(set(r1src['val'])):  # reporting only
    out['r1_val_ce:'+s]=assistant_ce(m,v1ids,v1mask,d,[i for i,x in enumerate(r1src['val']) if x==s])
    out['r1_test512_ce:'+s]=assistant_ce(m,t1ids,t1mask,d,[i for i,x in enumerate(r1src['test'][:512]) if x==s])
   for c in cats:
    sel=[i for i,r in enumerate(rows2['test']) if r['category']==c];out['r2_test_ce:'+c]=assistant_ce(m,t2ids,t2mask,d,sel)
   out.update(evaluate(m,val,tok,corpus,d))
  out.update(grounded_probe(m,tok,wow_rows,d,n=2 if LOCAL else 200))
  require(all(math.isfinite(v) for v in out.values() if isinstance(v,float)),'nonfinite metric')
  return out
 gens={}
 vi=VOICE_ITEMS[:3] if LOCAL else VOICE_ITEMS;mn=4 if LOCAL else 32
 # SFT-800 (adapter off) and SFT3 teacher (adapter on) references
 set_lora_enabled(teacher,False);ref_sft800=final_metrics(teacher,tdev);gens['sft800']=voice_generations(teacher,tok,tdev,vi,mn)
 set_lora_enabled(teacher,True);ref_sft3=final_metrics(teacher,tdev);gens['sft3_teacher']=voice_generations(teacher,tok,tdev,vi,mn)
 summary.update(status='preflight_passed',teacher_summary=str(s3path),audited_round2_targets=audited,round2_train_examples=int(len(r2tr_ids)),round1_replay_examples=int(len(r1tr_ids)),ref_sft800=ref_sft800,ref_sft3_teacher=ref_sft3)
 atomic_json(OUTPUT/'train_summary.json',summary);atomic_json(OUTPUT/'voice_generations.json',gens)
 print('DISTILL PREFLIGHT PASSED',json.dumps({'sft800':ref_sft800,'sft3':ref_sft3},default=str),flush=True)
 for name in ['tokenizer.json','fair_corpus.jsonl','frozen_prompts.json']:shutil.copyfile(base/name,OUTPUT/name)
 r1_cap=ref_sft800['r1_val_ce']+R1_VAL_SLACK
 if not RUN_TRAINING and not LOCAL:summary['status']='preflight_passed_no_training';return
 short=np.argsort(row_lengths(np.asarray(trainids[:2000])))[:8]  # LOCAL smoke uses the 8 shortest rows only
 with (OUTPUT/'metrics.jsonl').open('a',buffering=1) as log:
  log.write(json.dumps({'phase':'reference','sft800':ref_sft800,'sft3':ref_sft3})+'\n')
  for si,(name,layer_map,cap,expected) in enumerate(STUDENTS):
   remaining=global_deadline-time.monotonic()
   if not LOCAL and remaining<cap+FINAL_RESERVE_SECONDS:
    summary['students'][name]={'status':'skipped_time','remaining_s':remaining};atomic_json(OUTPUT/'train_summary.json',summary);continue
   require(name=='D8' and layer_map==D8_LAYER_MAP,'DISTILL-3 trains D8 only')
   ip=[p for p in INPUT_ROOT.rglob('student_D8_best.pt') if sha(p)==D8_INIT_SHA];require(len(ip)==1,'attach exactly ONE DISTILL-2 output with student_D8_best.pt sha '+D8_INIT_SHA)
   ick=torch.load(ip[0],map_location='cpu',weights_only=True)
   require(ick['stage']=='distill2' and ick['student']=='D8' and list(ick['layer_map'])==D8_LAYER_MAP and ick['step']==D8_INIT_STEP and ick['prereg_sha256']==DISTILL2_PREREG,'init is not the DISTILL-2 D8 best checkpoint')
   require(ick.get('init_checkpoint_sha256')==DISTILL1_D8_SHA,'init is not in the DISTILL-1 -> DISTILL-2 lineage')
   require(ick['teacher']=={'sft800_sha256':SFT800_SHA,'sft3_adapter_sha256':SFT3_ADAPTER_SHA} and ick['tokenizer_sha256']==EXPECTED_TOK and ick['meta']['arch']==dict(EXPECTED_ARCH,n_layers=8),'init lineage/arch mismatch')
   torch.manual_seed(SEED);arch=dict(ick['meta']['arch']);model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=False,**arch);model.load_state_dict(ick['model'],strict=True)
   require(model.lm_head.weight.data_ptr()==model.tok_emb.weight.data_ptr() and count_parameters(model,False)==expected,'init param count / tie');summary['init_checkpoint']={'path':str(ip[0]),'step':ick['step'],'distill2_val':ick['metrics']};del ick
   frozen_snap=apply_freeze(model,expected);model.to(dev).train()
   ckpath=OUTPUT/f'student_{name}_best.pt'
   def blob(step,metrics):
    return {'model':{k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()},'meta':{'arch':arch,'attn':'plain','vocab_size':16000,'tie_weights':True},'stage':'distill3','student':name,'layer_map':layer_map,'step':step,'init_checkpoint_sha256':D8_INIT_SHA,'freeze':{'blocks':list(range(FREEZE_BLOCKS)),'embeddings':['tok_emb','pos_emb'],'tied_lm_head':True,'frozen_params':EXPECTED_FROZEN_PARAMS,'trainable_params':EXPECTED_TRAINABLE_PARAMS,'lora_on_frozen':False},
            'teacher':{'sft800_sha256':SFT800_SHA,'sft3_adapter_sha256':SFT3_ADAPTER_SHA},'prereg_sha256':PREREG_SHA,'tokenizer_sha256':EXPECTED_TOK,'metrics':metrics}
   def save(step,metrics):
    assert_frozen(model,frozen_snap,'save-'+str(step));tmp=Path(str(ckpath)+'.tmp');torch.save(blob(step,metrics),tmp);chk=torch.load(tmp,map_location='cpu',weights_only=True);require(chk['student']==name and chk['prereg_sha256']==PREREG_SHA and chk['stage']=='distill3','save verify');del chk;os.replace(tmp,ckpath)
   trainable=[p for p in model.parameters() if p.requires_grad];require(sum(p.numel() for p in trainable)==EXPECTED_TRAINABLE_PARAMS,'optimizer trainable count')
   opt=torch.optim.AdamW(trainable,lr=LR,betas=(.9,.95),weight_decay=WEIGHT_DECAY);scaler=torch.amp.GradScaler(dev.type,enabled=dev.type=='cuda')
   micro=2 if LOCAL else MICRO;g1,g2=(1,1) if LOCAL else (GROUPS_R1,GROUPS_R2);warm=1 if LOCAL else WARMUP_STEPS
   init=val_metrics(model,dev);model.train();log.write(json.dumps({'student':name,'step':0,'phase':'init',**init})+'\n')
   sel=lambda mm:SEL_W_R2*mm['r2_val_ce']+SEL_W_R1*mm['r1_val_ce']  # DISTILL-3 selection (E2 is the binding gate)
   best=sel(init);best_step=0;bad=0;save(0,init)
   rng=np.random.default_rng(SEED+si)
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
    for gr in opt.param_groups:gr['lr']=lr_now
    opt.zero_grad(set_to_none=True);ces=0.;kla=0.;klp=0.
    for srcname,g in groups:
     x,y,pm=trimmed_batch(pools[srcname][0],pools[srcname][1],g,dev)
     with torch.no_grad(),amp(tdev):tl,_=teacher(x.to(tdev))
     tl=tl.to(dev)
     with amp(dev):sl,_=model(x)
     ce=F.cross_entropy(sl.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum')
     klpos=kl_positions(sl,tl,KL_TEMP);ka=(klpos*(y!=-100)).sum();kp=(klpos*pm).sum()
     require(torch.isfinite(ce).item() and torch.isfinite(ka).item() and torch.isfinite(kp).item(),'nonfinite loss')
     loss=(W_CE[srcname]*ce+W_KLA[srcname]*ka)/n_as+W_KLP[srcname]*kp/n_pr
     scaler.scale(loss).backward();ces+=float(ce.detach());kla+=float(ka.detach());klp+=float(kp.detach());tokens+=int(x.numel());del tl,sl,klpos
    scaler.unscale_(opt);gn=float(torch.nn.utils.clip_grad_norm_(trainable,1.));scaler.step(opt);scaler.update();step+=1
    if step%25==0 or LOCAL:
     row={'student':name,'step':step,'epoch':epoch,'phase':'train','ce_assist':ces/n_as,'kl_assist':kla/n_as,'kl_prompt':klp/n_pr,'grad_norm':gn,'lr':lr_now,'tok_per_s':tokens/(time.monotonic()-t0)}
     log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
    if (not LOCAL and step%EVAL_EVERY==0):
     mt=val_metrics(model,dev);model.train();ok=mt['r1_val_ce']<=r1_cap;mt['r1_epochs']=pools['r1'][4]+pools['r1'][3]/len(pools['r1'][2]);mt['r2_epochs']=pools['r2'][4]+pools['r2'][3]/len(pools['r2'][2])
     log.write(json.dumps({'student':name,'step':step,'phase':'eval','r1_within_E2_slack_on_val':ok,'selection':sel(mt),**mt})+'\n');print('EVAL',name,step,json.dumps(mt),ok,flush=True)
     if sel(mt)<best-1e-4:best=sel(mt);best_step=step;bad=0;save(step,{k:v for k,v in mt.items() if not k.endswith('_epochs')})
     else:bad+=1
     if bad>=PATIENCE:stop='early_stop';break
   mt=val_metrics(model,dev)
   if sel(mt)<best-1e-4 or LOCAL:best=sel(mt);best_step=step;save(step,mt)
   assert_frozen(model,frozen_snap,'end-of-train')
   require(not LOCAL or step<=2,'CPU smoke may take at most 2 steps');train_s=time.monotonic()-t0;del opt,scaler,model,trainable;gc.collect()
   if dev.type=='cuda':torch.cuda.empty_cache()
   st={'status':'trained','stop_reason':stop,'steps':step,'r1_epochs':pools['r1'][4]+pools['r1'][3]/len(pools['r1'][2]),'r2_epochs':pools['r2'][4]+pools['r2'][3]/len(pools['r2'][2]),'train_cap_effective_s':cap_eff,'frozen_params':EXPECTED_FROZEN_PARAMS,'trainable_params':EXPECTED_TRAINABLE_PARAMS,'freeze_blocks':list(range(FREEZE_BLOCKS)),'train_seconds':train_s,'best_step':best_step,'best_selection_metric':best,'tokens_padded_trimmed':tokens,'init_val':init}
   if best_step<0:
    st.update(status='no_valid_checkpoint',eligible=False);summary['students'][name]=st;atomic_json(OUTPUT/'train_summary.json',summary);continue
   ck=torch.load(ckpath,map_location='cpu',weights_only=True);sm=JarvisTransformer(vocab_size=16000,attn='plain',**ck['meta']['arch']);sm.load_state_dict(ck['model'],strict=True);sm.to(dev).eval()
   require(count_parameters(sm,False)==expected and ck['step']==best_step and ck['stage']=='distill3','reloaded student differs')
   require(sm.lm_head.weight.data_ptr()==sm.tok_emb.weight.data_ptr(),'reloaded head untied');assert_frozen(sm,frozen_snap,'reload')
   fm=final_metrics(sm,dev);gens[name]=voice_generations(sm,tok,dev,vi,mn);del sm,ck;gc.collect()
   E={'E1_r2_test_beats_sft800':fm['r2_test_ce_all']<ref_sft800['r2_test_ce_all'],'E2_r1_test_not_forgotten':fm['r1_test_ce']<=ref_sft800['r1_test_ce']+R1_VAL_SLACK,
      'E3_grounded_not_much_worse_than_sft3':fm['probe_unsupported_rate']<=ref_sft3['probe_unsupported_rate']+0.10,'E4_artifact_ok':True}
   st.update(final=fm,eligibility=E,eligible=all(E.values()),checkpoint=ckpath.name,checkpoint_sha256=sha(ckpath),params=expected,layer_map=layer_map)
   summary['students'][name]=st;atomic_json(OUTPUT/'train_summary.json',summary);atomic_json(OUTPUT/'voice_generations.json',gens)
   log.write(json.dumps({'student':name,'phase':'final',**fm,**E})+'\n');print('FINAL',name,json.dumps(fm),'ELIGIBILITY',json.dumps(E),flush=True)
 summary.update(status='complete',promotion='NOT automatic: eligible students go to frozen local staging (PREREG promotion gates 1-6) and Lanner review; live untouched')
try:
 main()
except BaseException as exc:
 summary.update(status='failed_closed',error=type(exc).__name__+': '+str(exc));traceback.print_exc();raise
finally:
 summary['end_et']=datetime.now(ZoneInfo('America/New_York')).isoformat();summary['total_wall_seconds']=time.monotonic()-START_WALL
 atomic_json(OUTPUT/'train_summary.json',summary);print('SUMMARY',json.dumps(summary,default=str)[:4000],flush=True)
