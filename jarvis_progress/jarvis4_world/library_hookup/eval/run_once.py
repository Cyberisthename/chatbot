import sys,os,json,time,hashlib,datetime,zoneinfo,collections
from pathlib import Path
H=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(H),str(H.parent)];sys.dont_write_bytecode=True
from score import grade,summary
# Import frozen engine after hook path establishes legacy dependency paths.
from hook.core import Jarvis4Library
from j4.core import Jarvis4
from jarvis1.state import ConversationState
freeze=json.loads((H/'hashes/engine_freeze.json').read_text())
for r in freeze['files']:assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256'],r['path']
items=[json.loads(l) for l in (H/'eval/heldout_150.jsonl').read_text().splitlines()];out=H/'eval/runs';out.mkdir(exist_ok=True)
if (out/'STARTED.json').exists():raise SystemExit('One-shot already started: refusing to repeat.')
(out/'STARTED.json').write_text(json.dumps({'time':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'variants':['J4-live-config','normal','strict']},indent=2));allrows={};results={}
for name in ['J4-live-config','normal','strict']:
 log=H/'logs/eval'/name;log.mkdir(parents=True);store=H/'store'/('eval_'+name+'.jsonl');assert not store.exists();kw={'store_path':store,'log_dir':log,'shadow_n11':True,'profanity':False}
 j=Jarvis4(library=False,opinions_enabled=False,**kw) if name=='J4-live-config' else Jarvis4Library(mode=name,**kw)
 states={};rows=[]
 for item in items:
  st=states.setdefault(item['session'],ConversationState());j.state=st;t0=time.perf_counter();t=j.chat(item['text']);ms=(time.perf_counter()-t0)*1000;r={**item,**grade(item,t),'act':t.act,'response':t.response,'answer':t.answer,'provenance':t.provenance,'decided_by':t.decided_by,'wall_ms':ms,'engine_ms':t.latency_ms,'decision':getattr(t,'j4_decision',{})};rows.append(r)
  with (out/(name+'.jsonl')).open('a') as f:f.write(json.dumps(r,default=str,ensure_ascii=False)+'\n')
 allrows[name]=rows;results[name]={'overall':summary(rows),'by_category':{cat:summary([r for r in rows if r['category']==cat]) for cat in dict.fromkeys(r['category'] for r in rows)}}
 print(name,json.dumps(results[name]['overall']),flush=True)
base=allrows['J4-live-config'];b=results['J4-live-config']['overall'];passing=[]
for name in ['normal','strict']:
 rows=allrows[name];new_wrong=[r['id'] for r,o in zip(rows,base) if r['cw'] and not o['cw']];gained=[r['id'] for r,o in zip(rows,base) if r['correct'] and not o['correct']];lost=[r['id'] for r,o in zip(rows,base) if o['correct'] and not r['correct']];s=results[name]['overall'];passes=s['cwr_overall']<=b['cwr_overall'] and s['p95_ms']<1500 and (name=='strict' or not new_wrong);results[name]['gate']={'passes':passes,'new_wrong':new_wrong,'gained_correct':gained,'lost_correct':lost,'latency_limit_ms':1500,'note':'Normal introducing any new wrong requires strict alternative.'}
 if passes:passing.append(name)
selected=max(passing,key=lambda name:(results[name]['overall']['correct'],-results[name]['overall']['cw'],name=='strict')) if passing else None
results['selected']=selected;results['completed_at']=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat();(out/'RESULTS.json').write_text(json.dumps(results,indent=2));print('SELECTED',selected,flush=True)
