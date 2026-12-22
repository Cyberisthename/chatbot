"""Mechanical selection/reformatting of existing HUMAN text, never response generation.
OASST human flags + human ancestors; Taskmaster written workers; Dolly employees;
SQuAD human extractive answers. No pretrained classifier/embedding/LLM is used.
"""
import os,json,gzip,hashlib,re,unicodedata,collections
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).parent;SRC=ROOT/'human_sources';OUT=ROOT/'jarvis-human-sft';OUT.mkdir(exist_ok=True)
TOK=Tokenizer.from_file('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')
STATS=collections.Counter();rows=[];seen=set();LENGTH=513
BAD=re.compile(r'https?://|www\.|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b(?:password|api[ _-]?key|credit card|social security|sexual|porn\w*|suicid\w*|bomb|methamphetamine|openai|chatgpt|gpt[- ]?[2345]|llama|qwen|anthropic|claude|as an ai language model)\b',re.I)
BAD=re.compile(BAD.pattern+r'|\b(?:\+?\d[\d -]{7,}\d)\b|\bmy name is\b|\bi (?:was born|grew up|live in|am called|am from)\b',re.I)
ACTION=re.compile(r"\b(?:i(?:'ve| have| just| will|'ll| can| am able to)|we(?:'ve| have| will|'ll))\b.{0,70}\b(?:book|reserv|order|purchas|charg|cancel|send|deliver|call)\w*|\b(?:your|the)\s+(?:order|ride|reservation|booking|payment|purchase)\b.{0,70}\b(?:placed|confirmed|complete|booked|accepted|charged|sent|arriv|ready|scheduled)|\bconfirmation\s+(?:number|code)\b",re.I)
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def norm(x):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',x).lower()).strip()
def split(group):
 v=int(digest(group)[:8],16)%100
 return 'train'if v<90 else ('val'if v<95 else'test')
def enc(s):return TOK.encode(s).ids
def crop_facts(context,answer):
 at=context.find(answer)
 if at<0:return None
 e=TOK.encode(context);off=e.offsets
 spans=[i for i,(a,b)in enumerate(off)if b>at and a<at+len(answer)]
 if not spans or len(spans)>192:return None
 left=max(0,spans[0]-48);right=min(len(off),left+256)
 if spans[-1]>=right:left=max(0,spans[-1]-255);right=min(len(off),left+256)
 result=context[off[left][0]:off[right-1][1]]
 return result if answer in result else None

def add(source,group,uid,question,answer,history=None,facts='',license='',proof=None):
 question=str(question).strip();answer=str(answer).strip();history=list(history or [])
 if not question or not answer:STATS[source+':empty']+=1;return
 if BAD.search(question+' '+answer+' '+facts) or ACTION.search(answer):STATS[source+':safety_or_false_action']+=1;return
 aid=enc(answer)
 if not 1<=len(aid)<=(192 if source=='oasst1' else 96) or len(enc(question))>128:STATS[source+':length']+=1;return
 if TOK.decode(aid)!=answer or 2 in aid:STATS[source+':tokenizer_lossy']+=1;return
 key=digest(norm(facts)+'\n'+norm(question)+'\n'+norm(answer))
 if key in seen:STATS[source+':duplicate']+=1;return
 history=[(r,t.strip())for r,t in history if t.strip() and not BAD.search(t) and not ACTION.search(t)][-6:]
 def prefix():
  h='\n'.join(('USER'if r in ['user','prompter','USER'] else'JARVIS')+': '+t for r,t in history)
  return 'FACTS:\n'+facts+'\n'+(('HISTORY:\n'+h+'\n')if h else'')+'USER:\n'+question+'\nJARVIS:\n'
 pid=[1]+enc(prefix())
 while len(pid)+len(aid)+1>LENGTH and history:
  history=history[1:];pid=[1]+enc(prefix())
 if len(pid)+len(aid)+1>LENGTH:STATS[source+':too_long_after_history_crop']+=1;return
 ids=pid+aid+[1];mask=[False]*len(pid)+[True]*(len(aid)+1)
 assert TOK.decode(ids[len(pid):-1])==answer
 assert not any(mask[:len(pid)]) and all(mask[len(pid):])
 seen.add(key);rows.append({'source':source,'group':group,'id':uid,'split':split(group),'question':question,'answer':answer,'facts':facts,'history':history,'prefix':prefix(),'human_target':True,'license':license,'provenance':proof or {},'target_sha256':digest(answer),'ids':ids,'mask':mask})
 STATS[source+':kept']+=1

def label(msg,name):
 x=msg.get('labels')or{}
 if isinstance(x,list):x={a['name']:a for a in x}
 v=x.get(name)
 return v.get('value')if isinstance(v,dict) else v

def human(msg):
 return msg.get('synthetic')is False and not msg.get('model_name') and msg.get('deleted')is False and msg.get('review_result')is True and msg.get('lang')=='en'
def walk(msg,path,tree):
 if not human(msg):STATS['oasst:excluded_nonhuman_or_unknown_ancestor']+=1;return
 current=path+[msg]
 if msg.get('role')=='assistant' and path and path[-1].get('role')=='prompter':
  q=label(msg,'quality');spam=label(msg,'spam');pii=label(msg,'pii');inappropriate=label(msg,'not_appropriate')
  if (q is not None and q>=.5 and msg.get('rank')in[0,None] and spam==0 and pii==0 and inappropriate==0):
   add('oasst1','oasst:'+tree,msg['message_id'],path[-1]['text'],msg['text'],[(p['role'],p['text'])for p in path[:-1]],license='Apache-2.0',proof={'source_file':'2023-04-12_oasst_ready.trees.jsonl.gz','tree':tree,'human_ancestor_ids':[p['message_id']for p in current],'synthetic':False,'model_name':None,'quality':q,'rank':msg.get('rank')})
  else:STATS['oasst:quality_or_rank']+=1
 for child in msg.get('replies')or[]:walk(child,current,tree)
with gzip.open(SRC/'oasst1_ready.trees.jsonl.gz','rt')as f:
 for line in f:
  d=json.loads(line)
  if d.get('tree_state')=='ready_for_export':walk(d['prompt'],[],d['message_tree_id'])
print('OASST',dict(STATS),flush=True)

reserved={json.loads(l)['id']for l in Path('/workspace/jarvis/own_model_assess/fair_corpus.jsonl').read_text().splitlines()}
for d in json.loads((SRC/'taskmaster1_self.json').read_text()):
 uid=d['conversation_id']if 'conversation_id'in d else d['conversationId']
 if uid in reserved:STATS['taskmaster:reserved_eval']+=1;continue
 history=[]
 for i,u in enumerate(d['utterances']):
  role=u['speaker'];text=u['text']
  if role=='ASSISTANT' and history and history[-1][0]=='USER':
   # Do not teach transaction confirmations or false capabilities, even as historical context.
   if not any(ACTION.search(x[1])for x in history):
    add('taskmaster1_self','tm:'+uid,uid+':'+str(i),history[-1][1],text,history[:-1],license='CC-BY-4.0',proof={'source_file':'TM-1-2019/self-dialogs.json','conversation_id':uid,'assistant_index':i,'authorship':'2019 human crowdworker wrote both roles'})
  history.append((role,text))
print('TASKMASTER',dict(STATS),flush=True)

for i,line in enumerate((SRC/'dolly15k.jsonl').read_text().splitlines()):
 d=json.loads(line);ctx=d.get('context','');ans=d.get('response','').strip()
 if not ctx or d.get('category') not in ['closed_qa','information_extraction']:continue
 facts=crop_facts(ctx,ans)
 if not facts:STATS['dolly:nonextractive_or_long']+=1;continue
 group='dolly_context:'+digest(norm(ctx))
 add('dolly15k_grounded',group,'dolly:'+str(i),d['instruction'],ans,facts=facts,license='CC-BY-SA-3.0',proof={'source_file':'databricks-dolly-15k.jsonl','row':i,'category':d['category'],'authorship':'human employees instructed not to use generative AI','support':'verbatim answer is a substring of retained human/Wikipedia context','context_sha256':digest(ctx),'wikipedia_attribution':'Wikipedia editors and contributors; https://www.wikipedia.org/'})

# Bounded extractive grounding subset; grouped by article BEFORE splitting.
squad=json.loads((SRC/'squad2_train.json').read_text());candidates=[]
for article in squad['data']:
 for paragraph in article['paragraphs']:
  context=paragraph['context']
  for q in paragraph['qas']:
   if q.get('is_impossible'):STATS['squad:unanswerable_skipped_no_human_abstention_prose']+=1;continue
   if not q.get('answers'):continue
   a=q['answers'][0];answer=a['text'];at=a['answer_start']
   if context[at:at+len(answer)]!=answer:continue
   candidates.append((digest(q['id']),article['title'],q,context,answer))
for _,title,q,context,answer in sorted(candidates)[:3000]:
 facts=crop_facts(context,answer)
 if not facts:continue
 add('squad2_grounded','squad_article:'+title,'squad:'+q['id'],q['question'],answer,facts=facts,license='CC-BY-SA-4.0',proof={'source_file':'train-v2.0.json','question_id':q['id'],'article_title':title,'wikipedia_attribution':'https://en.wikipedia.org/wiki/'+title.replace(' ','_'),'authorship':'human question and annotated extractive answer','support':'verbatim human answer span retained in FACTS'})

# Exact normalized question/context groups must not cross splits, including repeated siblings.
# Assign any duplicate input to a single deterministic split, irrespective of target variation.
input_groups={}
for r in rows:
 key=digest(norm(r['prefix'])) if len(enc(r['prefix']))>64 else 'short:'+r['group']+r['id']
 input_groups.setdefault(key,[]).append(r)
parent={r['group']:r['group']for r in rows}
def root(x):
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
for rs in input_groups.values():
 a=root(rs[0]['group'])
 for r in rs[1:]:parent[root(r['group'])]=a
for r in rows:r['split']=split(root(r['group']))
# Stable shuffle/order does not depend on mutable source ordering.
rows.sort(key=lambda r:digest(r['source']+':'+r['id']))
caps={'oasst1':20000,'taskmaster1_self':8000,'dolly15k_grounded':2000,'squad2_grounded':3000};counts=collections.Counter();selected=[]
for r in rows:
 if counts[r['source']]<caps[r['source']]:selected.append(r);counts[r['source']]+=1
rows=selected
assert all(r['human_target']for r in rows)
manifest={'name':'jarvis-human-sft','created_by':'mechanical selection only; no generated targets','format':'FACTS / optional HISTORY / USER / JARVIS; ordinary own-BPE delimiters','context':512,'stored_width':513,'tokenizer_sha256':'56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492','no_external_model_used':True,'persona_examples_included':0,'unanswerables_included':0,'reserved_fair_ids':sorted(reserved),'filters':dict(STATS),'source_caps':caps,'sources':[],'splits':{},'files':[],'limitations':['OASST metadata and visible text filters cannot prove no contributor pasted unmarked machine prose; spot review remains advisable.','Split by full tree/conversation/article plus exact normalized duplicate-input components. Approximate semantic near-duplicate clustering is NOT claimed.','No synthetic persona, refusal, counterfactual or paraphrase targets. No model outputs, raw-mode logs or research reports are training data.','Only exact-substring grounded targets are retained; no invented full-sentence expansions.','New persona/style examples require independently human-authored targets.']}
sources=[('oasst1_ready.trees.jsonl.gz','https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz','Apache-2.0'),('taskmaster1_self.json','https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-1-2019/self-dialogs.json','CC-BY-4.0'),('dolly15k.jsonl','https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl','CC-BY-SA-3.0'),('squad2_train.json','https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json','CC-BY-SA-4.0')]
for name,url,lic in sources:
 with (SRC/name).open('rb')as f:sh=hashlib.file_digest(f,'sha256').hexdigest()
 manifest['sources'].append({'file':name,'url':url,'sha256':sh,'bytes':(SRC/name).stat().st_size,'license':lic})
with gzip.open(OUT/'examples.jsonl.gz','wt')as audit:
 for r in rows:audit.write(json.dumps({k:v for k,v in r.items()if k not in ['ids','mask','_input_group_split']},ensure_ascii=False)+'\n')
for s in ['train','val','test']:
 rr=[r for r in rows if r['split']==s];ids=np.zeros((len(rr),LENGTH),dtype=np.uint16);masks=np.zeros((len(rr),LENGTH),dtype=np.bool_)
 for i,r in enumerate(rr):ids[i,:len(r['ids'])]=r['ids'];masks[i,:len(r['mask'])]=r['mask']
 assert all(not masks[i,0]and masks[i].sum()>0 for i in range(len(rr)))
 np.save(OUT/(s+'_ids.npy'),ids);np.save(OUT/(s+'_mask.npy'),masks)
 manifest['splits'][s]={'examples':len(rr),'input_tokens_real':sum(len(r['ids'])-1 for r in rr),'input_tokens_padded':len(rr)*512,'assistant_loss_tokens':int(masks[:,1:].sum()),'grounded_examples':sum(bool(r['facts'])for r in rr),'by_source':dict(collections.Counter(r['source']for r in rr))}
require=lambda ok,msg: None if ok else (_ for _ in ()).throw(RuntimeError(msg))
require(manifest['splits']['train']['examples']>1000,'Too few human SFT examples')
require(manifest['splits']['train']['grounded_examples']>100,'Grounded corpus missing')
for p in sorted(OUT.iterdir()):
 if p.is_file() and '.box-store-snap-'not in p.name and p.name!='SFT_MANIFEST.json':
  with p.open('rb')as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  manifest['files'].append({'file':p.name,'bytes':p.stat().st_size,'sha256':h})
(OUT/'SFT_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
# Human-readable audit samples, not rewritten by the bot.
with (ROOT/'HUMAN_SFT_AUDIT_SAMPLES.txt').open('w')as f:
 for src in sorted({r['source']for r in rows}):
  for r in [r for r in rows if r['source']==src][:5]:f.write(json.dumps({k:v for k,v in r.items()if k not in ['ids','mask']},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'splits':manifest['splits'],'filters':manifest['filters']},indent=2),flush=True)
