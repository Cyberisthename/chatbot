"""Collect one pass of the frozen eval against a staging server. No scoring here."""
import json,sys,time,requests,hashlib
from pathlib import Path
E=Path(__file__).resolve().parent
assert hashlib.sha256((E/'eval_items.json').read_bytes()).hexdigest()=='8a0678ac341dc4368068226bb4345af169dd85cde8610efe954245e69ed2baf6'
U,config,worker,out=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4]
D=json.loads((E/'eval_items.json').read_text());rows=[]
def post(m,s=''):
 t=time.perf_counter();r=requests.post(U+'/api/chat',json={'message':m,'session':s},timeout=15);r.raise_for_status();d=r.json();d['wall_seconds']=time.perf_counter()-t;return d
for it in D['items']:
 s=''
 if config in ('B','C'):s=post('/voice sft')['session']
 for i,turn in enumerate(it['turns']):
  d=post(turn['q'],s);s=d['session']
  rows.append({'config':config,'id':it['id'],'category':it['category'],'turn':i,'q':turn['q'],'reply':d['reply'],'wall_seconds':d['wall_seconds'],'act':d['diagnostics'].get('act'),'answer_value':d['diagnostics'].get('answer_value'),'own_voice':d['diagnostics'].get('own_voice'),'response_source':d['diagnostics'].get('response_source')})
raw=[]
if config in ('B','C'):
 W='http://127.0.0.1:'+worker+'/generate'
 for conv in D['raw_prompts']:
  # J6 /raw format: earlier turns given as alternating User/JARVIS lines exactly as written in the prompt list
  lines=[];hist=conv[:-1]
  for j,h in enumerate(hist):lines.append(('User: ' if j%2==0 else 'JARVIS: ')+h)
  lines+=['User: '+conv[-1],'JARVIS:']
  a=requests.post(W,json={'prompt':'\n'.join(lines),'mode':'raw','seconds':9},timeout=15).json()
  h='\n'.join(('USER: ' if j%2==0 else 'JARVIS: ')+x for j,x in enumerate(hist))
  p='FACTS:\n\n'+(('HISTORY:\n'+h+'\n') if hist else '')+'USER:\n'+conv[-1]+'\nJARVIS:\n'
  b=requests.post(W,json={'prompt':p,'mode':'grounded','seconds':3.2},timeout=15).json()
  raw.append({'conv':conv,'raw_format':{k:a[k] for k in ['text','seconds','tokens','stop']},'sft_format_no_facts':{k:b[k] for k in ['text','seconds','tokens','stop']}})
json.dump({'config':config,'url':U,'rows':rows,'raw_samples':raw},open(out,'w'),indent=1)
print(config,len(rows),'turns; max wall',round(max(r['wall_seconds'] for r in rows),3))
