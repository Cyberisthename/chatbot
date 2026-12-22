import sys,json
from pathlib import Path
H=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(H));from j5.core import Jarvis5
from jarvis1.state import ConversationState
j=Jarvis5(mode='combined',store_path=H/'store/dev.jsonl',log_dir=H/'logs/dev',shadow_n11=True,profanity=False);out=[]
def session(qs):
 j.state=ConversationState();rows=[]
 for q in qs:
  t=j.chat(q);r={'q':q,'reply':t.response,'act':t.act,'decision':t.j5_decision};rows.append(r);print(q,'->',t.act,t.response,flush=True)
  assert 'Are you asking a question, correcting something, or just chatting?'not in t.response
 out.extend(rows);return rows
r=session(['hi','good you','nm','bet']);assert all(x['act']=='chitchat' for x in r);assert r[1]['decision']['selected_act']=='RECIPROCAL';assert r[1]['decision']['expected_before']['kind']=='WELLBEING';assert 'ready'in r[1]['reply'] or 'here'in r[1]['reply']
r=session(["I'm tired",'just listen','mostly my commute','nah']);assert all(x['act']=='chitchat' for x in r)
r=session(['What is the capital of France?','and Germany?','how about Japan?']);assert 'Paris'in r[0]['reply'] and 'Berlin'in r[1]['reply'] and 'Tokyo'in r[2]['reply']
r=session(['I enjoy building model trains','new topic: photography','what is 3+3']);assert 'photography'in r[1]['reply'] and r[2]['reply']=='6'
r=session(['Can we practice addition?','13','another one']);assert '8 + 5'in r[0]['reply'] and 'Correct'in r[1]['reply']
r=session(['When was the Qelvan bridge built?','It was built in 1827.','When was the Qelvan bridge built?']);assert r[0]['act']=='abstain' and r[1]['act']=='learn' and '1827'in r[2]['reply'] and 'you'in r[2]['reply'].lower()
r=session(['When was the Tarlon tower built?','3+3 is 6','I just did']);assert 'checked'in r[1]['reply'].lower() and 'right'in r[2]['reply'].lower()
(H/'logs/dev_results.json').write_text(json.dumps(out,indent=2,default=str));print('DEV PASS',len(out))
