#!/usr/bin/env python3
"""JARVIS-9 STAGING wrapper. Imports the frozen JARVIS-8 staging module (J5 engine, sessions, prompts, commands) unchanged
and replaces only the '/voice sft' path: J9 eligibility + guard9 + latency budget with fallback to the grounded stack reply."""
import os,sys,json,time,hashlib,importlib.util,re,urllib.request
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
ROOT=Path(__file__).resolve().parent;J8=ROOT.parent/'jarvis8_sft_voice'
os.environ.setdefault('J8_PORT',os.environ.get('J9_PORT','8299'));os.environ.setdefault('J8_WORKER_PORT','8298')
os.environ.setdefault('J8_STORE',str(ROOT/'store/staging_taught_facts.jsonl'))
assert os.environ['J8_PORT'] not in ('8099','8107','8199') and os.environ['J8_WORKER_PORT'] not in ('8107','8198')
spec=importlib.util.spec_from_file_location('j8web',str(J8/'web_server.py'));j8=importlib.util.module_from_spec(spec);spec.loader.exec_module(j8)
sys.path.insert(0,str(ROOT));import guard9
from j5.acts import expectation
from jarvis1.state import ConversationState
BUILD=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ['web_server9.py','worker9.py','guard9.py'])+j8.BUILD.encode()).hexdigest()[:16]
j8.BUILD=BUILD  # Amendment 01: X-Jarvis-Build header must match /health
TOTAL=float(os.environ.get('J9_TOTAL_BUDGET','0.62'));GEN=float(os.environ.get('J9_GEN_BUDGET','0.40'))
OK_ACTS={'chitchat','answer','clarify'}
def ask(prompt,seconds):
 req=urllib.request.Request(j8.WORKER+'/generate',data=json.dumps({'prompt':prompt,'max_new':16,'seconds':seconds,'mode':'grounded'}).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=seconds+.15) as r:return json.load(r)
def eligible9(message,t,taught):
 ok,why=j8.voice_eligible(message,t,taught)
 if not ok:return ok,why
 if t.act not in OK_ACTS:return False,'act_not_voiced:'+str(t.act)
 if len(guard9.words(guard9.strip_cite(t.response)))>24:return False,'stack_reply_too_long'
 if len(guard9.words(message))>12:return False,'message_too_long'
 return True,'eligible'
def chat(message,sid):
 start=time.perf_counter()
 with j8.LOCK:
  st=j8.SESS.get(sid)
  if st is None:
   st=ConversationState()
   if j8.DEFAULT_VOICE=='sft':st.focus['voice_mode']='sft'
   j8.SESS[st.session_id]=st
  j8.SESSION_LOCKS.setdefault(st.session_id,__import__('threading').Lock())
 cmd=message.strip().lower()
 if st.focus.get('voice_mode','off')!='sft' or cmd.startswith('/'):
  r=j8.chat(message,st.session_id);r['diagnostics']['wrapper']='JARVIS-9-guard-STAGING';r['diagnostics']['build']=BUILD;return r
 with j8.SESSION_LOCKS[st.session_id]:
  before=j8.store_len()
  with j8.LOCK:
   j8.J.state=st;t=j8.J.chat(message)
   previous=st.turns[-2].response if len(st.turns)>1 else '';stack_reply=t.response;taught=j8.store_len()!=before
  v={'enabled':True,'mode':'sft','attempted':False,'used':False,'model':j8.OWN_MODEL};draft=None
  ok,reason=eligible9(message,t,taught);v['reason']=reason
  if ok:
   v['attempted']=True
   try:
    remaining=min(GEN,TOTAL-(time.perf_counter()-start)-.03)
    if remaining<=.05:raise TimeoutError('budget')
    draft=ask(j8.sft_prompt(st,t,stack_reply),remaining)
    if draft.get('sha256')!=j8.OWN_HASH:raise ValueError('fingerprint')
    if draft.get('deadline_exceeded') or draft['stop'] in ('deadline','max_tokens','context'):approved,why=False,'truncated:'+draft['stop']
    else:approved,why=guard9.check(draft['text'],stack_reply,message,t.act,t.answer,previous)
    if approved and time.perf_counter()-start>TOTAL:approved,why=False,'timeout_total'
    v.update(used=approved,reason=why,generation_seconds=round(draft['seconds'],3),tokens=draft['tokens'],input_tokens=draft['input_tokens'],stop=draft['stop'],cache_hit=draft.get('cache_hit'),draft_text=draft['text'])
    if approved:
     cite=' '.join(guard9.guard8.CITE.findall(stack_reply)).strip()
     with j8.LOCK:
      t.response=draft['text']+((' '+cite) if cite else '');t.decided_by='own-model:319M:grounded_rephrase_g9'
      t.provenance=list(t.provenance or [])+[{'module':'own-model-319M','provenance':'grounded_rephrase_of_stack_reply','checkpoint_sha256':j8.OWN_HASH,'guard':'guard9'}]
      c=st.focus.get('j5_context')
      if isinstance(c,dict):c['last_reply']=t.response;c['expected']=expectation(t.response,t.act);c['expected']['topic']=c.get('topic')
   except Exception as e:v['reason']='fallback_'+type(e).__name__
  v['stack_reply']=stack_reply
  with j8.AUDIT_LOCK,(j8.LOG/'voice_audit.jsonl').open('a') as f:f.write(json.dumps({'session':st.session_id,'message':message,'voice':v,'draft':draft,'final_reply':t.response},default=str)+'\n')
  d=j8.base_diag(t,st,v,start);d['wrapper']='JARVIS-9-guard-STAGING';d['build']=BUILD
  return {'session':st.session_id,'reply':t.response,'diagnostics':d}
class H(j8.H):
 def do_GET(self):
  if self.path=='/health':return self.send(200,{'version':'JARVIS-5','ready':True,'build':BUILD,'wrapper':'JARVIS-9-guard-STAGING','variant':j8.J.diag['j4']['variant'],**j8.J.diag,'own_voice':{'model':j8.OWN_MODEL,'checkpoint_sha256':j8.OWN_HASH,'default':j8.DEFAULT_VOICE}})
  return self.send(200,j8.PAGE.replace('STAGING JARVIS-8','STAGING JARVIS-9'),'text/html; charset=utf-8')
 def do_POST(self):
  if self.path!='/api/chat':return self.send(404,{})
  try:
   n=int(self.headers.get('Content-Length',0))
   if n<0 or n>12000:return self.send(413,{'error':'request too large'})
   b=json.loads(self.rfile.read(n) or '{}')
   if not isinstance(b,dict):return self.send(400,{'error':'JSON object required'})
   sid=b.get('session');sid=sid if isinstance(sid,str) else ''
   return self.send(200,chat(str(b.get('message',''))[:1500],sid))
  except Exception as e:return self.send(500,{'error':type(e).__name__,'reply':'Something went wrong; please rephrase.'})
if __name__=='__main__':
 print(f'READY J9 staging port={j8.PORT} build={BUILD} default_voice={j8.DEFAULT_VOICE}',flush=True);j8.Server(('127.0.0.1',j8.PORT),H).serve_forever()
