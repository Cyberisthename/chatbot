"""DEV/regression actual HTTP sessions; exact hi/good you is not held-out."""
import requests,sys,json
U=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8099';rows=[]
def ask(q,s=None,check=None):
 b={'message':q}
 if s:b['session']=s
 r=requests.post(U+'/api/chat',json=b,timeout=15);r.raise_for_status();d=r.json();a=d['diagnostics'];assert a['version']=='JARVIS-5' and a.get('context_trace'),d
 if s:assert s==d['session'],'session not preserved'
 assert 'Are you asking a question, correcting something, or just chatting?'not in d['reply']
 assert a['context_trace'].get('expected_after')is not None,'missing expected-next state'
 if check:assert check(d),d
 rows.append({'q':q,**d});return d['session']
s=ask('hi',check=lambda d:d['diagnostics']['context_trace']['expected_after']['kind']=='WELLBEING')
s=ask('good you',s,lambda d:d['diagnostics']['act']=='chitchat' and d['diagnostics']['context_trace']['selected_act']=='RECIPROCAL' and any(x in d['reply'] for x in ['ready','here','following']))
s=ask('nm',s,lambda d:d['diagnostics']['act']=='chitchat');s=ask('wbu',s,lambda d:d['diagnostics']['context_trace']['selected_act']=='RECIPROCAL');ask('k',s,lambda d:d['diagnostics']['act']=='chitchat')
s=ask('I am worried about school',check=lambda d:d['diagnostics']['act']=='chitchat' and 'notes'not in d['reply']);s=ask('just listen',s,lambda d:'listen'in d['reply'].lower());s=ask('mostly my workload',s,lambda d:'workload'in d['reply']);ask('nah',s,lambda d:d['diagnostics']['act']=='chitchat')
s=ask('What is the capital of France?',check=lambda d:'Paris'in d['reply']);ask('and Germany?',s,lambda d:'Berlin'in d['reply'] and 'resolved_question'in d['diagnostics']['context_trace'])
s=ask('new topic: drawing',check=lambda d:'drawing'in d['reply']);s=ask('whats 3+3',s,lambda d:d['reply']=='6');s=ask('3+3 is 6',s,lambda d:'checked'in d['reply']);ask('I just did',s,lambda d:'right'in d['reply'])
s=ask('Can we practice addition?',check=lambda d:'8 + 5'in d['reply']);ask('13',s,lambda d:'Correct'in d['reply'])
print(json.dumps({'url':U,'checks':len(rows),'passed':True,'turns':rows},indent=2))
