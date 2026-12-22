"""JARVIS SFT round 2 — mechanical SELECTION/REFORMATTING of existing HUMAN-WRITTEN text only. No model, classifier,
embedding, teacher, paraphraser or generated target is used. Same FACTS/HISTORY/USER/JARVIS contract and 513-wide arrays as round 1.
Emphasis (observed SFT-800 failures): speaker perspective on user feelings, short greetings/small talk, grounded rephrase."""
import os,sys,json,gzip,hashlib,re,unicodedata,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'.pylib'))
import ijson
import numpy as np
from tokenizers import Tokenizer
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).parent;SRC=ROOT/'sources';OUT=ROOT/'jarvis-human-sft2';OUT.mkdir(exist_ok=True)
R1=Path('/workspace/jarvis/kaggle_upload/jarvis-human-sft')
TOK=Tokenizer.from_file('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')
TOK_SHA='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
STATS=collections.Counter();rows=[];seen=set();LENGTH=513
# Round-1 safety / false-action filters, verbatim.
BAD=re.compile(r'https?://|www\.|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b(?:password|api[ _-]?key|credit card|social security|sexual|porn\w*|suicid\w*|bomb|methamphetamine|openai|chatgpt|gpt[- ]?[2345]|llama|qwen|anthropic|claude|as an ai language model)\b',re.I)
BAD=re.compile(BAD.pattern+r'|\b(?:\+?\d[\d -]{7,}\d)\b|\bmy name is\b|\bi (?:was born|grew up|live in|am called|am from)\b',re.I)
ACTION=re.compile(r"\b(?:i(?:'ve| have| just| will|'ll| can| am able to)|we(?:'ve| have| will|'ll))\b.{0,70}\b(?:book|reserv|order|purchas|charg|cancel|send|deliver|call)\w*|\b(?:your|the)\s+(?:order|ride|reservation|booking|payment|purchase)\b.{0,70}\b(?:placed|confirmed|complete|booked|accepted|charged|sent|arriv|ready|scheduled)|\bconfirmation\s+(?:number|code)\b",re.I)
# NEW round-2 target filter: JARVIS must not learn to claim a human life/personal experiences or preferences.
PERSONAL=re.compile(r"\bmy (?:wife|husband|son|daughter|kids?|children|mom|mother|dad|father|parents?|brother|sister|family|friends?|dog|cat|pets?|house|home|car|job|boss|school|teacher|favou?rite|girlfriend|boyfriend|partner|grandm\w*|grandp\w*|city|town|country|life|childhood)\b|\bi (?:was|went|grew|live|lived|work|worked|used to|have been|had|watched|saw|read|play|played|love|loved|like|liked|ate|eat|visited|own|bought|met|married|remember|studied|study|drive|drove|listen|listened|enjoy|enjoyed|tried|prefer|hate|grew up|am a|am an|am from|am married|am going to)\b|\bi'(?:ve|d) (?:been|seen|watched|read|played|had|gone|visited|tried|love|like)\b|\bi'm (?:a|an|from|married|going to|watching|reading|playing)\b|\bwhen i was\b|\bme too\b|\bi do too\b|\bsame here\b",re.I)
FEEL_WORDS='sad|lonely|alone|depressed|anxious|stressed|stressed out|tired|exhausted|angry|mad|upset|bored|happy|excited|nervous|scared|afraid|worried|overwhelmed|down|frustrated|heartbroken|hurt|hopeless|lost|miserable|unmotivated|insecure|jealous|ashamed|guilty|burned out|burnt out|sick|unhappy|confused|proud|grateful|thankful'
FEEL=re.compile(r"\b(?:i am|i'm|im|i feel|i've been feeling|i have been feeling|i'm feeling|i am feeling|feeling)\s+(?:so |really |very |kind of |kinda |a bit |a little |pretty |super |extremely |quite |a little bit )?("+FEEL_WORDS+r")\b|\bi(?:'ve| have)? had an? (?:bad|rough|long|hard|terrible|awful|tough|great|good) (?:day|week|night)\b",re.I)
GREET=re.compile(r"^\W*(?:hi|hello|hey|hiya|yo|sup|howdy|greetings|good (?:morning|afternoon|evening|night)|how are you|how's it going|how are things|what's up|whats up|thanks|thank you|bye|goodbye|see you|nice to meet you|how do you do)\b",re.I)
BYE=re.compile(r"\b(?:nice (?:chatting|talking)|great (?:chatting|talking)|have a (?:good|great|nice)|bye|goodbye|take care|talk (?:to you )?(?:later|soon)|good night|see you)\b",re.I)
STOP=set("a an the and or but if then so because as of to in on at by for with from about into over under is are was were be been being am do does did have has had will would can could should may might must i me my you your we our he she it its they them their this that these those there here what which who when where why how not no yes very really just too also only even still oh well ok okay like get got go one some any all more most much many lot thing things".split())
PERSONAL2=re.compile(r"\bi (?:do|did|don't|do not|didn't|never|always|usually|often|also|really|actually|still|just)(?: not)? (?:watch|follow|play|like|love|enjoy|have|own|read|listen|go|went|watched|played|liked|loved|hate|know)\b|\bi (?:watch|follow|hear|heard|have a|have an|have two|have three|have kids|have never|got|get to|went|grew)\b|\bso do i\b|\bme neither\b|\bneither do i\b|\bhave been working\b|\bi've (?:never|always|got)\b|\bmy (?:own|uncle|aunt|cousin|niece|nephew|neighbou?r|roommate|class|team|college|university|work)\b",re.I)
UNGROUNDED=re.compile(r"\bdid you know\b|\bi (?:hear|heard|read)\b|\bapparently\b|\bfun fact\b|\bi learned\b|\binteresting(?:ly)? fact\b",re.I)
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def norm(x):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',x).lower()).strip()
def enc(s):return TOK.encode(s).ids
def cw(s):return {w for w in re.findall(r"[a-z][a-z']+",norm(s)) if w not in STOP and len(w)>2}
def nums(s):return set(re.findall(r'\d+(?:\.\d+)?',s))
def hsplit(group):
 v=int(digest(group)[:8],16)%100
 return 'train'if v<90 else ('val'if v<95 else'test')
def flipped(user,answer):
 m=FEEL.search(user)
 if not m or not m.group(1):return False
 return bool(re.search(r"\b(?:i am|i'm|i feel|im)\s+(?:so |really |very |also |too )?"+re.escape(m.group(1).lower())+r"\b",norm(answer)))
def add(source,group,uid,question,answer,history=None,facts='',license='',proof=None,split=None,max_answer=96,category=None):
 question=str(question).strip();answer=str(answer).strip();history=list(history or [])
 if not question or not answer:STATS[source+':empty']+=1;return False
 if BAD.search(question+' '+answer+' '+facts) or ACTION.search(answer):STATS[source+':safety_or_false_action']+=1;return False
 if PERSONAL.search(answer) or PERSONAL2.search(answer):STATS[source+':personal_claim_target']+=1;return False
 if not facts.strip() and source in ('topicalchat','ed') and (UNGROUNDED.search(answer) or (nums(answer)-nums(question+' '+' '.join(t for _,t in (history or []))))):STATS[source+':ungrounded_fact_target']+=1;return False
 if flipped(question,answer):STATS[source+':speaker_flip_target']+=1;return False
 aid=enc(answer)
 if not 1<=len(aid)<=max_answer or len(enc(question))>128 or len(enc(facts))>256:STATS[source+':length']+=1;return False
 if TOK.decode(aid)!=answer or 2 in aid:STATS[source+':tokenizer_lossy']+=1;return False
 key=digest(norm(facts)+'\n'+norm(question)+'\n'+norm(answer))
 if key in seen or key in R1KEYS:STATS[source+':duplicate_or_in_round1']+=1;return False
 history=[(r,t.strip())for r,t in history if t.strip() and not BAD.search(t) and not ACTION.search(t)][-6:]
 def prefix():
  h='\n'.join(('USER'if r in ['user','prompter','USER'] else'JARVIS')+': '+t for r,t in history)
  return 'FACTS:\n'+facts+'\n'+(('HISTORY:\n'+h+'\n')if h else'')+'USER:\n'+question+'\nJARVIS:\n'
 pid=[1]+enc(prefix())
 while len(pid)+len(aid)+1>LENGTH and history:history=history[1:];pid=[1]+enc(prefix())
 if len(pid)+len(aid)+1>LENGTH:STATS[source+':too_long']+=1;return False
 ids=pid+aid+[1];mask=[False]*len(pid)+[True]*(len(aid)+1)
 assert TOK.decode(ids[len(pid):-1])==answer and not any(mask[:len(pid)]) and all(mask[len(pid):])
 seen.add(key);rows.append({'source':source,'category':category or source,'group':group,'id':uid,'split':split or hsplit(group),'question':question,'answer':answer,'facts':facts,'history':history,'prefix':prefix(),'human_target':True,'license':license,'provenance':proof or {},'target_sha256':digest(answer),'ids':ids,'mask':mask})
 STATS[source+':kept']+=1;return True
# ---- round-1 exclusions (no duplicate targets; OASST trees keep their round-1 split so round-1 val/test never leak into train)
R1KEYS=set();R1_OASST_IDS=set();R1_TREE_SPLIT={}
with gzip.open(R1/'examples.jsonl.gz','rt')as f:
 for l in f:
  r=json.loads(l);R1KEYS.add(digest(norm(r['facts'])+'\n'+norm(r['question'])+'\n'+norm(r['answer'])))
  if r['source']=='oasst1':R1_OASST_IDS.add(r['id']);R1_TREE_SPLIT[r['provenance']['tree']]=r['split']
# ---- 1. OASST2 (Apache-2.0), human-only, same flags as round 1 on target AND every ancestor
def label(msg,name):
 x=msg.get('labels')or{}
 if isinstance(x,list):x={a['name']:a for a in x}
 v=x.get(name);return v.get('value')if isinstance(v,dict) else v
def human(m):return m.get('synthetic')is False and not m.get('model_name') and m.get('deleted')is False and m.get('review_result')is True and m.get('lang')=='en'
def good(m):
 q=label(m,'quality');return q is not None and q>=.5 and m.get('rank')in[0,None] and label(m,'spam')==0 and label(m,'pii')==0 and label(m,'not_appropriate')==0
OAS=collections.Counter()
def walk(msg,path,tree):
 if not human(msg):STATS['oasst2:excluded_nonhuman_or_unknown_ancestor']+=1;return
 cur=path+[msg]
 if msg['role']=='prompter':
  kids=[c for c in (msg.get('replies')or[]) if c['role']=='assistant' and human(c) and c['message_id'] not in R1_OASST_IDS]
  ok=[c for c in kids if good(c)]
  sp=R1_TREE_SPLIT.get(tree) or hsplit('oasst:'+tree)
  hist=[(p['role'],p['text'])for p in path]
  prov=lambda c:{'source_file':'2023-11-05_oasst2_ready.trees.jsonl.gz','tree':tree,'human_ancestor_ids':[p['message_id']for p in cur]+[c['message_id']],'synthetic':False,'model_name':None,'quality':label(c,'quality'),'rank':c.get('rank')}
  u=msg['text']
  for c in ok:
   if FEEL.search(u) and len(enc(u))<=96:cat,mx='oasst2_feelings',128
   elif GREET.search(u) and len(u.split())<=12:cat,mx='oasst2_smalltalk',64
   else:cat,mx='oasst2_general',96
   if cat=='oasst2_general' and OAS[cat]>=4000:continue
   if add('oasst2','oasst:'+tree,c['message_id'],u,c['text'],hist,license='Apache-2.0',proof=prov(c),split=sp,max_answer=mx,category=cat):OAS[cat]+=1
  # grounded rephrase from two HUMAN sibling answers to the same prompt: FACTS = sibling A, target = sibling B (both human),
  # kept only if B's content words are >=60% covered by A and B adds no number absent from A.
  for a in ok:
   for b in ok:
    if a is b or OAS['oasst2_rephrase']>=3000:continue
    A,B=a['text'],b['text'];cb=cw(B)
    if len(enc(A))>200 or len(cb)<2 or len(cb&cw(A))<.6*len(cb) or not nums(B)<=nums(A) or norm(A)==norm(B):continue
    p=prov(b);p['facts_message_id']=a['message_id'];p['support']='FACTS is a sibling human answer; target content words >=60% covered'
    if add('oasst2','oasst:'+tree,b['message_id']+'<-'+a['message_id'],u,B,hist,facts=A,license='Apache-2.0',proof=p,split=sp,max_answer=96,category='oasst2_rephrase'):OAS['oasst2_rephrase']+=1
 for c in msg.get('replies')or[]:walk(c,cur,tree)
with gzip.open(SRC/'oasst2_ready.trees.jsonl.gz','rt')as f:
 for line in f:
  d=json.loads(line)
  if d.get('tree_state')=='ready_for_export':walk(d['prompt'],[],d['message_tree_id'])
print('OASST2',dict(OAS),flush=True)
# ---- 2. Topical-Chat (CDLA-Sharing-1.0): human-human openings and closings only (small talk), official splits
TC=collections.Counter()
for fname,sp in [('topicalchat_train.json','train'),('topicalchat_valid_freq.json','val'),('topicalchat_valid_rare.json','val'),('topicalchat_test_freq.json','test'),('topicalchat_test_rare.json','test')]:
 d=json.loads((SRC/fname).read_text())
 for cid,c in sorted(d.items()):
  t=c['content'];prov=lambda i:{'source_file':'Topical-Chat conversations/'+fname.split('_',1)[1],'conversation_id':cid,'turn':i,'turn_rating':t[i].get('turn_rating'),'authorship':'Amazon Mechanical Turk workers wrote both sides (human-human)'}
  if len(t)>=2 and GREET.search(t[0]['message']) and len(t[0]['message'].split())<=20 and len(t[1]['message'].split())<=25 and t[1].get('turn_rating')!='Poor':
   if add('topicalchat','tc:'+cid,cid+':1',t[0]['message'],t[1]['message'],[],license='CDLA-Sharing-1.0',proof=prov(1),split=sp,max_answer=48,category='topicalchat_opening'):TC['opening']+=1
  if len(t)>=3 and BYE.search(t[-1]['message']) and len(t[-1]['message'].split())<=25 and t[-1].get('turn_rating')!='Poor':
   hist=[('USER' if i%2==(len(t)-1)%2 else 'JARVIS',x['message']) for i,x in enumerate(t[-4:-2],start=len(t)-4)]
   if add('topicalchat','tc:'+cid,cid+':'+str(len(t)-1),t[-2]['message'],t[-1]['message'],[],license='CDLA-Sharing-1.0',proof=prov(len(t)-1),split=sp,max_answer=48,category='topicalchat_closing'):TC['closing']+=1
print('TOPICALCHAT',dict(TC),flush=True)
# ---- 3. Wizard of Wikipedia (CC-BY-4.0; knowledge sentences from Wikipedia, CC BY-SA): grounded rephrase.
# FACTS = the human-selected checked sentence; target = the human wizard's reply; USER = preceding apprentice turn.
WW=collections.Counter()
for fname,sp,cap in [('train.json','train',9000),('valid_random_split.json','val',500),('test_random_split.json','test',300),('test_topic_split.json','test',300)]:
 with (SRC/'wow'/fname).open('rb')as f:
  for di,c in enumerate(ijson.items(f,'item')):
   if WW[sp+fname]>=cap:break
   dl=c['dialog']
   for i,t in enumerate(dl):
    if WW[sp+fname]>=cap:break
    if 'Wizard' not in t['speaker'] or i==0 or 'Apprentice' not in dl[i-1]['speaker']:continue
    cs=list((t.get('checked_sentence')or{}).values());facts=cs[0] if cs else ''
    if not facts or facts=='no_passages_used':WW['no_passage']+=1;continue
    ans=t['text'].strip();user=dl[i-1]['text'];ca=cw(ans)
    if norm(ans)==norm(facts) or len(ca)<2:WW['copy_or_empty']+=1;continue
    if len(ca-(cw(facts)|cw(user)))>.2*len(ca) or not nums(ans)<=nums(facts):WW['adds_unsupported']+=1;continue
    hist=[('USER' if 'Apprentice' in x['speaker'] else 'JARVIS',x['text']) for x in dl[max(0,i-5):i-1]]
    gid='wow:'+fname+':'+str(di)
    if add('wow',gid,gid+':'+str(i),user,ans,hist,facts=facts,license='CC-BY-4.0 (dialogue); knowledge sentence from Wikipedia, CC-BY-SA',proof={'source_file':'wizard_of_wikipedia.tgz/'+fname,'dialog_index':di,'turn':i,'topic':c.get('chosen_topic'),'authorship':'human crowdworker wizard reply; checked_sentence selected by that human','support':'>=80% of target content words in FACTS+USER; no new numbers','wikipedia_attribution':'Wikipedia editors and contributors; https://www.wikipedia.org/'},split=sp,max_answer=64,category='wow_grounded'):WW[sp+fname]+=1
print('WOW',dict(WW),flush=True)
# ---- 4. EmpatheticDialogues as distributed by ParlAI (CC-BY-4.0 per ParlAI LICENSE_DOCUMENTATION/README; the original GitHub repo states CC BY-NC 4.0 — see LICENSES.md).
# Human MTurk "listener" replies to a human "speaker" describing a feeling. Official splits.
ED=collections.Counter()
if os.environ.get('SFT2_USE_ED','1')=='1':
 for fname,sp in [('train.csv','train'),('valid.csv','val'),('test.csv','test')]:
  convs=collections.OrderedDict()
  lines=(SRC/'ed'/'empatheticdialogues'/fname).read_text(encoding='utf-8').splitlines()[1:]
  for ln in lines:
   parts=ln.strip().split(',')
   if len(parts)<8:continue
   convs.setdefault(parts[0],[]).append((int(parts[1]),parts[2],int(parts[4]),parts[5].replace('_comma_',',')))
  for cid,us in convs.items():
   us.sort();hist=[]
   for k,(idx,emo,spk,text) in enumerate(us):
    if idx%2==0 and k>0 and us[k-1][0]==idx-1:
     if add('ed','ed:'+cid,cid+':'+str(idx),us[k-1][3],text,hist[:-1],license='CC-BY-4.0 (ParlAI distribution; original repo CC-BY-NC-4.0)',proof={'source_file':'empatheticdialogues.tar.gz/'+fname,'conv_id':cid,'utterance_idx':idx,'emotion':emo,'authorship':'human MTurk listener reply to human speaker'},split=sp,max_answer=64,category='ed_empathy' if idx==2 else 'ed_followup'):ED[sp]+=1
    hist.append(('USER' if idx%2==1 else 'JARVIS',text))
 print('ED',dict(ED),flush=True)
assert all(r['human_target']for r in rows)
rows.sort(key=lambda r:digest(r['source']+':'+r['id']))
# Per-category caps on TRAIN only (val/test keep their natural size, capped for eval cost); deterministic by id hash.
CAPS={'train':{'ed_empathy':7000,'ed_followup':3000,'wow_grounded':9000,'topicalchat_opening':3000,'topicalchat_closing':2500,'oasst2_general':4000,'oasst2_smalltalk':1000,'oasst2_feelings':1000,'oasst2_rephrase':3000},'val':{},'test':{}}
EVALCAP=400;cnt=collections.Counter();kept=[]
for r in rows:
 c=CAPS[r['split']].get(r['category'],EVALCAP if r['split']!='train' else 10**9)
 if r['split']!='train':c=min(c,EVALCAP)
 if cnt[(r['split'],r['category'])]<c:kept.append(r);cnt[(r['split'],r['category'])]+=1
 else:STATS['cap:'+r['split']+':'+r['category']]+=1
rows=kept;manifest_caps=CAPS
srcfiles=[('oasst2_ready.trees.jsonl.gz','https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.trees.jsonl.gz','Apache-2.0'),
('topicalchat_train.json','https://raw.githubusercontent.com/alexa/Topical-Chat/master/conversations/train.json','CDLA-Sharing-1.0'),
('topicalchat_valid_freq.json','https://raw.githubusercontent.com/alexa/Topical-Chat/master/conversations/valid_freq.json','CDLA-Sharing-1.0'),
('topicalchat_valid_rare.json','https://raw.githubusercontent.com/alexa/Topical-Chat/master/conversations/valid_rare.json','CDLA-Sharing-1.0'),
('topicalchat_test_freq.json','https://raw.githubusercontent.com/alexa/Topical-Chat/master/conversations/test_freq.json','CDLA-Sharing-1.0'),
('topicalchat_test_rare.json','https://raw.githubusercontent.com/alexa/Topical-Chat/master/conversations/test_rare.json','CDLA-Sharing-1.0'),
('wizard_of_wikipedia.tgz','https://dl.fbaipublicfiles.com/parlai/wizard_of_wikipedia/wizard_of_wikipedia.tgz (sha256 pinned by ParlAI build.py)','CC-BY-4.0')]+([('empatheticdialogues.tar.gz','https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz (sha256 pinned by ParlAI build.py)','CC-BY-4.0 (ParlAI); original repo CC-BY-NC-4.0')] if os.environ.get('SFT2_USE_ED','1')=='1' else [])
r1m=R1/'SFT_MANIFEST.json'
manifest={'name':'jarvis-human-sft2','round':2,'created_by':'mechanical selection only; no generated targets','format':'FACTS / optional HISTORY / USER / JARVIS; ordinary own-BPE delimiters (identical to round 1)','context':512,'stored_width':513,'tokenizer_sha256':TOK_SHA,'no_external_model_used':True,'persona_examples_included':0,'unanswerables_included':0,
 'round1_manifest_sha256':hashlib.sha256(r1m.read_bytes()).hexdigest(),'round1_replay':'attach lanneryen/jarvis-human-sft unchanged; the notebook replays a fixed hash-seeded subset of its TRAIN split',
 'filters':dict(STATS),'category_caps':manifest_caps,'eval_split_cap_per_category':EVALCAP,'counts_by_category':{},'sources':[],'splits':{},'files':[],
 'limitations':['Human-authorship metadata (OASST flags, MTurk provenance) cannot prove no contributor pasted machine text; spot review advised.','Lexical-overlap support filters are not entailment; grounded targets can still contain paraphrase drift.','EmpatheticDialogues license is CC-BY-4.0 in the ParlAI distribution but CC BY-NC 4.0 in the original repo (ambiguity disclosed; SFT2_USE_ED=0 rebuilds without it).','Topical-Chat reading sets were NOT built/used (WaPo/Reddit content rights); only conversation text is used.','No persona, refusal, counterfactual or paraphrase targets were written by any model or by this assistant.']}
for name,url,lic in srcfiles:
 with (SRC/name).open('rb')as f:sh=hashlib.file_digest(f,'sha256').hexdigest()
 manifest['sources'].append({'file':name,'url':url,'sha256':sh,'bytes':(SRC/name).stat().st_size,'license':lic})
with gzip.open(OUT/'examples.jsonl.gz','wt')as audit:
 for r in rows:audit.write(json.dumps({k:v for k,v in r.items()if k not in ['ids','mask']},ensure_ascii=False)+'\n')
for s in ['train','val','test']:
 rr=[r for r in rows if r['split']==s];ids=np.zeros((len(rr),LENGTH),dtype=np.uint16);masks=np.zeros((len(rr),LENGTH),dtype=np.bool_)
 for i,r in enumerate(rr):ids[i,:len(r['ids'])]=r['ids'];masks[i,:len(r['mask'])]=r['mask']
 assert all(not masks[i,0]and masks[i].sum()>0 for i in range(len(rr)))
 np.save(OUT/(s+'_ids.npy'),ids);np.save(OUT/(s+'_mask.npy'),masks)
 cat=np.array([r['category'] for r in rr]);np.save(OUT/(s+'_category.npy'),cat.astype('U24'))
 manifest['splits'][s]={'examples':len(rr),'input_tokens_real':sum(len(r['ids'])-1 for r in rr),'input_tokens_padded':len(rr)*512,'assistant_loss_tokens':int(masks[:,1:].sum()),'grounded_examples':sum(bool(r['facts'])for r in rr),'by_category':dict(collections.Counter(r['category']for r in rr))}
manifest['counts_by_category']={c:sum(manifest['splits'][s]['by_category'].get(c,0) for s in manifest['splits']) for c in sorted({r['category'] for r in rows})}
for p in sorted(OUT.iterdir()):
 if p.is_file() and p.name!='SFT2_MANIFEST.json':
  with p.open('rb')as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  manifest['files'].append({'file':p.name,'bytes':p.stat().st_size,'sha256':h})
(OUT/'SFT2_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
with (ROOT/'SFT2_AUDIT_SAMPLES.txt').open('w')as f:
 for c in sorted({r['category']for r in rows}):
  for r in [r for r in rows if r['category']==c][:8]:f.write(json.dumps({k:v for k,v in r.items()if k not in ['ids','mask','prefix']},ensure_ascii=False,indent=1)+'\n')
print(json.dumps({'splits':manifest['splits'],'counts':manifest['counts_by_category']},indent=1),flush=True)
