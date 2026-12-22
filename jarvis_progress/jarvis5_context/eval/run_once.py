import sys,os,json,hashlib,time,datetime,zoneinfo
from pathlib import Path
H=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(H),str(H.parent/'jarvis4_world')];sys.dont_write_bytecode=True
from j5.core import Jarvis5
from j4.core import Jarvis4
from jarvis1.state import ConversationState
from score import grade,summarize
for rec in json.loads((H/'hashes/engine_freeze.json').read_text())['files']:assert hashlib.sha256((H/rec['path']).read_bytes()).hexdigest()==rec['sha256'],rec['path']
out=H/'eval/runs';out.mkdir(exist_ok=True)
if (out/'STARTED.json').exists():raise SystemExit('One-shot already started; refusing repeat')
(out/'STARTED.json').write_text(json.dumps({'at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'variants':['J4','rules','classifier','combined']},indent=2));sessions=[json.loads(l) for l in (H/'eval/heldout_120_sessions.jsonl').read_text().splitlines()];results={}
for name in ['J4','rules','classifier','combined']:
 log=H/'logs/eval'/name;log.mkdir(parents=True);store=H/'store'/('eval_'+name+'.jsonl');assert not store.exists();kw={'shadow_n11':True,'profanity':False,'log_dir':log,'store_path':store};j=Jarvis4(library=False,opinions_enabled=False,**kw)if name=='J4'else Jarvis5(mode=name,**kw);rows=[]
 for session in sessions:
  j.state=ConversationState();seen=set()
  for index,item in enumerate(session['turns']):
   start=time.perf_counter();t=j.chat(item['text']);ms=(time.perf_counter()-start)*1000;r={'session':session['id'],'category':session['category'],'index':index,**item,**grade(session,item,t),'act':t.act,'response':t.response,'answer':t.answer,'provenance':t.provenance,'decided_by':t.decided_by,'decision':getattr(t,'j5_decision',{}),'j4_decision':getattr(t,'j4_decision',{}),'wall_ms':ms,'repeat':t.response in seen};seen.add(t.response);rows.append(r)
   with (out/(name+'.jsonl')).open('a')as f:f.write(json.dumps(r,ensure_ascii=False,default=str)+'\n')
 results[name]={'overall':summarize(rows),'by_category':{cat:summarize([r for r in rows if r['category']==cat])for cat in dict.fromkeys(r['category']for r in rows)}};print(name,json.dumps(results[name]['overall']),flush=True)
base=results['J4']['overall'];passed=[]
for name in ['rules','classifier','combined']:
 r=results[name]['overall'];gate=r['conversation_accuracy']>base['conversation_accuracy']and r['factual_cwr_overall']<=base['factual_cwr_overall']and r['p95_ms']<1500 and r['unsupported_conversation_answers']==0;results[name]['gate']={'passes':gate,'conversation_improves':r['conversation_accuracy']>base['conversation_accuracy'],'fact_cwr_not_worse':r['factual_cwr_overall']<=base['factual_cwr_overall'],'latency':r['p95_ms']<1500,'no_unsupported_conversation_answer':r['unsupported_conversation_answers']==0}
 if gate:passed.append(name)
selected=max(passed,key=lambda n:(results[n]['overall']['conversation_correct'],-results[n]['overall']['factual_cw'],-results[n]['overall']['median_ms'],n=='combined'))if passed else None
results['selected']=selected;results['completed_at']=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat();(out/'RESULTS.json').write_text(json.dumps(results,indent=2));print('SELECTED',selected,flush=True)
