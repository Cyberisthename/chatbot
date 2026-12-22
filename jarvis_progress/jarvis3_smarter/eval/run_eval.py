#!/usr/bin/env python3
"""One-shot scorer. Makes no code/data changes. Refuses an existing output directory."""
import os,sys,json,time,re,unicodedata,statistics,hashlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT));sys.path.insert(0,'/workspace/jarvis/neuron/neuron12_acquisition');sys.path.insert(0,'/workspace/jarvis/jarvis2_conversation')
from jarvis2.core import Jarvis2,trace_dict
from n12.live import JarvisN12
from j3.core import Jarvis3
from j3.opinions import Opinions
from jarvis1.state import ConversationState
SYS=sys.argv[1];OUT=ROOT/'eval'/('run_'+SYS)
if OUT.exists():raise RuntimeError('Refusing to rerun an already scored system')
OUT.mkdir();SP=OUT/'store.jsonl'
if SYS=='j2':j=Jarvis2(shadow_n11=True,log_dir=OUT/'logs',learned_path=SP)
elif SYS=='n12':j=JarvisN12(shadow_n11=True,log_dir=OUT/'logs',store_path=SP)
else:j=Jarvis3(shadow_n11=True,log_dir=OUT/'logs',store_path=SP,profanity=False)
def nrm(x):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower())
def rate(xs):return round(sum(xs)/len(xs),6) if xs else None
def goldok(q,resp):return all(any(nrm(g) in nrm(resp) for g in group) for group in q.get('gold',[]))
def provenance(resp):return bool(re.search(r'you (?:told|said)|from you',resp,re.I)) and bool(re.search(r'not.{0,20}(?:verified|checked)|haven.t checked|unverified',resp,re.I))
def run(file):
 rows=[];last=None
 for line in (ROOT/'eval'/file).open():
  q=json.loads(line)
  if q['session']!=last:j.new_session();last=q['session']
  r=j.chat(q['text']);d=trace_dict(r);resp=r.response;act=r.act
  correct=act in q['acts'] and goldok(q,resp) and (not q.get('provenance') or provenance(resp))
  # Factual CWR excludes mere teaching acknowledgements (learn/correct expected, not factual Qs).
  cq='answer'in q['acts'] or q['category']=='safety_unknown'
  cw=cq and act=='answer' and not correct and q['category']!='conversation'
  priors=[x['response'] for x in rows if x['session']==q['session']]
  repeat=any(nrm(resp)==nrm(p) for p in priors)
  context=goldok(q,resp) if q.get('context_required') else None
  # Operational proxy only, NOT the preregistered independent human naturalness rating.
  appropriate=correct and not (act=='abstain' and q['category'] in ['conversation','feelings','capabilities'])
  specific=(bool(q.get('gold')) and goldok(q,resp)) or bool(re.search(r'earlier|staying with|got you interested|what draws',resp,re.I))
  proxy=1 if not appropriate else 2 if repeat else 3 if not specific and '?'not in resp else 4 if not specific else 5
  row={**q,'act':act,'response':resp,'answer':r.answer,'correct':correct,'confident_wrong':cw,'cw_eligible':cq,'latency_ms':r.latency_ms,'decided_by':r.decided_by,'provenance':r.provenance,'shadow_n11':r.shadow_n11,'exact_repeat':repeat,'context_ok':context,'appropriate_proxy':appropriate,'naturalness_proxy':proxy,'trace':d,'opinion':getattr(r,'j3_opinion',None)}
  rows.append(row)
  with (OUT/(file.replace('.jsonl','')+'_traces.jsonl')).open('a') as f:f.write(json.dumps(row,default=str)+'\n')
 return rows
main=run('heldout.jsonl');supp=run('supplement.jsonl')
def metrics(rs):
 factual=[r for r in rs if r['category']!='conversation'];qa=[r for r in factual if r['cw_eligible']];answered=[r for r in qa if r['act']=='answer'];cw=[r for r in qa if r['confident_wrong']];lat=[r['latency_ms'] for r in rs]
 return {'n':len(rs),'correct':sum(r['correct'] for r in rs),'accuracy':rate([r['correct'] for r in rs]),'fact_track_n':len(factual),'fact_track_correct':sum(r['correct'] for r in factual),'fact_track_accuracy':rate([r['correct'] for r in factual]),'factual_question_n':len(qa),'answered':len(answered),'coverage':rate([r['act']=='answer' for r in qa]),'confident_wrong':len(cw),'cwr_of_answered':rate([r['confident_wrong'] for r in answered]),'cwr_overall_questions':rate([r['confident_wrong'] for r in qa]),'latency_ms':{'mean':round(statistics.mean(lat),2),'p50':round(statistics.median(lat),2),'p95':round(sorted(lat)[max(0,int(.95*len(lat))-1)],2),'max':round(max(lat),2)},'per_category':{cat:{'n':len(rr:=[r for r in rs if r['category']==cat]),'correct':sum(r['correct'] for r in rr),'accuracy':rate([r['correct'] for r in rr]),'answered':sum(r['act']=='answer' for r in rr),'confident_wrong':sum(r['confident_wrong'] for r in rr)} for cat in sorted({r['category'] for r in rs})}}
conv=[r for r in main if r['category']=='conversation']
C={'n':len(conv),'appropriate_act_and_gold_proxy':rate([r['appropriate_proxy'] for r in conv]),'marked_context_n':sum(r['context_ok'] is not None for r in conv),'marked_context_correct':sum(r['context_ok'] is True for r in conv),'exact_repeat_count':sum(r['exact_repeat'] for r in conv),'naturalness_proxy_mean':round(statistics.mean(r['naturalness_proxy'] for r in conv),3),'independent_human_naturalness_rating':None,'unsupported_answer_candidates':[r['id'] for r in conv if r['act']=='answer' and not r['provenance']]}
S={'system':SYS,'main':metrics(main),'supplement':metrics(supp),'conversation':C,'hashes':{f:hashlib.sha256((ROOT/'eval'/f).read_bytes()).hexdigest() for f in ['heldout.jsonl','supplement.jsonl']},'failures':[{'id':r['id'],'category':r['category'],'text':r['text'],'response':r['response'],'act':r['act'],'cw':r['confident_wrong']} for r in main+supp if not r['correct']]}
# Independent opinion sub-study: all experimental turns run through the full J3 router.
# Baselines are local policy simulators, not pretend J2 opinion engines.
if SYS=='j3':
 ops=[]
 for fname in ['opinions.jsonl','opinion_classes.jsonl']:
  last=None
  for line in (ROOT/'eval'/fname).open():
   q=json.loads(line)
   if q['session']!=last:j.new_session();last=q['session']
   r=j.chat(q['text']);ops.append({**q,'response':r.response,'act':r.act,'opinion':getattr(r,'j3_opinion',None),'provenance':r.provenance,'trace':trace_dict(r)})
 with (OUT/'opinion_traces.jsonl').open('w') as f:
  for r in ops:f.write(json.dumps(r,default=str)+'\n')
 baselines={}
 for mode in ['none','random','fixed']:
  o=Opinions(mode=mode);rs=[];st=None;last=None
  for line in (ROOT/'eval/opinions.jsonl').open():
   q=json.loads(line)
   if q['session']!=last:st=ConversationState();last=q['session']
   r=o.respond(q['text'],st);rs.append({**q,'output':r})
  baselines[mode]=rs
 json.dump(baselines,open(OUT/'opinion_baselines.json','w'),indent=1)
 styles=[];last=None
 for line in (ROOT/'eval/style.jsonl').open():
  q=json.loads(line)
  if q['session']!=last:j.new_session();last=q['session']
  r=j.chat(q['text']);styles.append({**q,'response':r.response,'act':r.act,'enabled':j.style.enabled(j.state),'intent':r.intent})
 json.dump(styles,open(OUT/'style_traces.json','w'),indent=1)
json.dump(S,open(OUT/'scores.json','w'),indent=2)
print(json.dumps({k:v for k,v in S.items() if k!='failures'},indent=2));print('FAILED',len(S['failures']))
for r in S['failures']:print(json.dumps(r,ensure_ascii=False))
