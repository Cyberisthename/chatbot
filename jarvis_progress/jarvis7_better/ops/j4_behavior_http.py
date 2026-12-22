# Operational copy of frozen J4 tests; ONLY version/UI literal JARVIS-4 -> JARVIS-5. Behavioral assertions unchanged.
"""DEV/regression checks on actual HTTP process, never held-out evaluation."""
import requests,sys,json,re
URL=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8099';out=[]
def ask(q,session=None,check=None):
 b={'message':q}
 if session:b['session']=session
 r=requests.post(URL+'/api/chat',json=b,timeout=15);r.raise_for_status();d=r.json();assert d['diagnostics']['version']=='JARVIS-5',d
 if session:assert session==d['session'],'session lost'
 if check:assert check(d),d
 out.append({'q':q,'session':d['session'],'reply':d['reply'],'diagnostics':d['diagnostics']});return d['session']
health=requests.get(URL+'/health',timeout=5);health.raise_for_status();h=health.json();assert h['version']=='JARVIS-5' and not h['load_errors'],h
ui=requests.get(URL+'/',timeout=5);assert 'JARVIS-5'in ui.text and "'/api/chat'"in ui.text and 'session:sid'in ui.text and 'no-store'in ui.headers.get('Cache-Control','');assert ui.headers.get('X-Jarvis-Build')==h['build']
for q in ["I'm tired",'im tired','IM TIRED.','I am exhausted']:
 ask(q,check=lambda d:d['diagnostics']['act']=='chitchat' and 'notes'not in d['reply'] and 'missing'not in d['reply'] and 'sorry'not in d['reply'].lower())
for q in ["what's 3+3?",'whats 3+3','Whats 3+3!!!','what is 3 + 3','wats 3+3']:
 ask(q,check=lambda d:d['diagnostics']['act']=='answer' and d['reply']=='6' and 'calculation'in d['diagnostics']['decided_by'])
s=ask('When was the Qelbrin bridge built?',check=lambda d:d['diagnostics']['act']=='abstain')
s=ask('3+3 is 6',s,lambda d:'checked' in d['reply'].lower() and '6'in d['reply'] and 'gap'not in d['diagnostics']['decided_by'])
ask('I just did',s,lambda d:'right'in d['reply'].lower() and '6'in d['reply'] and 'happened next'not in d['reply'].lower())
ask('3+3 is 9',check=lambda d:'6'in d['reply'] and 'conflicting'in d['reply'])
ask('Do you know math?',check=lambda d:'arithmetic'in d['reply'] and d['diagnostics']['act']=='chitchat')
ask('How are you?',check=lambda d:d['diagnostics']['act']=='chitchat' and 'gap'not in d['diagnostics']['decided_by'])
s=ask('my cat is called Zuzu');ask('what did I say about my cat?',s,lambda d:'Zuzu'in d['reply'])
ask('What gas do humans breathe?',check=lambda d:'oxygen'in d['reply'].lower() and '22'not in d['reply'])
ask('What organ pumps blood in the human body?',check=lambda d:'heart'in d['reply'].lower() and '22'not in d['reply'])
print(json.dumps({'url':URL,'build':h['build'],'variant':h['variant'],'health':health.status_code,'checks':len(out)+2,'passed':True,'turns':out},indent=2))
