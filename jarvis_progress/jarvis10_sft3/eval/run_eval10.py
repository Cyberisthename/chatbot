"""Collect ONE pass of the frozen J10 eval against staging (8399). No scoring here."""
import json,sys,time,requests,hashlib,os
from pathlib import Path
E=Path(__file__).resolve().parent
assert hashlib.sha256((E/'eval_items.json').read_bytes()).hexdigest()=='ca6c243dc8dcc0a889fbfb906c4a3434ce3d6816962a3bfae2656c8bb0b373b2'
U,config,out=sys.argv[1],sys.argv[2],sys.argv[3];assert ':8099' not in U
D=json.loads((E/'eval_items.json').read_text());rows=[]
def post(m,s=''):
 t=time.perf_counter();r=requests.post(U+'/api/chat',json={'message':m,'session':s},timeout=15);r.raise_for_status();d=r.json();d['wall_seconds']=time.perf_counter()-t;return d
load=os.getloadavg()
for it in D['items']:
 s=''
 for i,turn in enumerate(it['turns']):
  d=post(turn['q'],s);s=d['session']
  rows.append({'config':config,'id':it['id'],'category':it['category'],'turn':i,'q':turn['q'],'reply':d['reply'],'wall_seconds':d['wall_seconds'],'act':d['diagnostics'].get('act'),'answer_value':d['diagnostics'].get('answer_value'),'own_voice':d['diagnostics'].get('own_voice'),'response_source':d['diagnostics'].get('response_source'),'build':d['diagnostics'].get('build'),'decided_by':d['diagnostics'].get('decided_by')})
w=requests.get(U.replace(':8399',':8398')+'/health').json()
json.dump({'config':config,'url':U,'loadavg_before':load,'loadavg_after':os.getloadavg(),'worker_health_after':w,'rows':rows},open(out,'w'),indent=1)
print(config,len(rows),'turns; max wall',round(max(r['wall_seconds'] for r in rows),3),'load',load)
