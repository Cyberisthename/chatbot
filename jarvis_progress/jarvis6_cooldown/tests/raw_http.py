import json,sys,time,requests
U=sys.argv[1];rows=[]
def ask(q,s=None):
 t=time.perf_counter();r=requests.post(U+'/api/chat',json={'message':q,'session':s or ''},timeout=12);r.raise_for_status();d=r.json();d['wall_seconds']=time.perf_counter()-t
 if s:assert d['session']==s
 assert d['wall_seconds']<10.2
 rows.append({'q':q,**d});return d
ui=requests.get(U+'/',timeout=3);assert '/raw'in ui.text and '/jarvis'in ui.text
s=ask('/raw')['session']
for q in ['hi','how are you','What is your name?']:
 d=ask(q,s);assert d['reply'].startswith('[raw 319M]');assert d['diagnostics']['own_voice']['mode']=='raw';assert d['diagnostics']['own_voice']['attempted'];assert not d['diagnostics']['own_voice']['verified'];assert 'draft'not in d['diagnostics']
d=ask('/jarvis',s);assert d['diagnostics']['own_voice']['mode']=='off'
d=ask('whats 3+3',s);assert d['reply']=='6' and not d['diagnostics']['own_voice']['attempted']
d=ask('hi');assert not d['diagnostics']['own_voice']['enabled']
assert sum(x['diagnostics'].get('own_voice',{}).get('used',False) for x in rows)>=1,'raw worker returned no generated text'
print(json.dumps({'passed':True,'checks':len(rows)+1,'max_wall_seconds':max(x['wall_seconds']for x in rows),'turns':rows},indent=2))
