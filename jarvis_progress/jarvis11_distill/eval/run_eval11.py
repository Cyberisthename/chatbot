"""Collect ONE pass of the frozen J11 staging_items against a staging URL. No scoring here."""
import json,sys,time,requests,hashlib,os
from pathlib import Path
E=Path(__file__).resolve().parent
ITEMS=E/'staging_items.json'
assert hashlib.sha256(ITEMS.read_bytes()).hexdigest()=='ca8506c5fa3e01a5638f6f5ed31857e3a7783ebd41886bab1de83973bf85857c'
U,config,out=sys.argv[1],sys.argv[2],sys.argv[3];assert ':8099' not in U and ':8107' not in U
# worker health port: web 8499 -> worker 8498 (same pairing as J10 8399/8398)
wh=U.replace(':8499',':8498').replace(':8399',':8398').replace(':8299',':8298')
D=json.loads(ITEMS.read_text());rows=[]
def post(m,s=''):
 t=time.perf_counter();r=requests.post(U+'/api/chat',json={'message':m,'session':s},timeout=15);r.raise_for_status();d=r.json();d['wall_seconds']=time.perf_counter()-t;return d
load=os.getloadavg()
for it in D['items']:
 s=''
 for i,turn in enumerate(it['turns']):
  d=post(turn['q'],s);s=d['session']
  rows.append({'config':config,'id':it['id'],'category':it['category'],'turn':i,'q':turn['q'],'reply':d['reply'],'wall_seconds':d['wall_seconds'],'act':d['diagnostics'].get('act'),'answer_value':d['diagnostics'].get('answer_value'),'own_voice':d['diagnostics'].get('own_voice'),'response_source':d['diagnostics'].get('response_source'),'build':d['diagnostics'].get('build'),'decided_by':d['diagnostics'].get('decided_by')})
w=requests.get(wh+'/health').json()
json.dump({'config':config,'url':U,'loadavg_before':load,'loadavg_after':os.getloadavg(),'worker_health_after':w,'rows':rows},open(out,'w'),indent=1)
print(config,len(rows),'turns; max wall',round(max(r['wall_seconds'] for r in rows),3),'load',load)
