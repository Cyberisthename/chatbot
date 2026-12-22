#!/usr/bin/env python3
"""Standalone optional voice wrapper around frozen J5; default OFF, fact engine unchanged."""
import os,sys,json,time,threading,signal,hashlib,urllib.request,urllib.error,copy
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;J5=ROOT.parent/'jarvis5_context';sys.path.insert(0,str(J5))
from j5.core import Jarvis5
from j5.acts import expectation
from j4.understanding import verify
from jarvis1.state import ConversationState
from guard import eligible,gate
LOG=ROOT/'logs/live';LOG.mkdir(exist_ok=True,parents=True)
J=Jarvis5(shadow_n11=True,store_path=os.environ.get('J6_STORE',str(ROOT/'store/live_taught_facts.jsonl')),mode='rules',log_dir=LOG,profanity=False)
# Reuse the original PAGE without importing/executing its server singleton.
import ast
page_ast=ast.parse((J5/'web_server.py').read_text())
PAGE=next(ast.literal_eval(n.value) for n in page_ast.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAGE' for t in n.targets))
PAGE=PAGE.replace('Context-aware local dialogue, local notes and math — no outside model.','Context-aware local dialogue, local notes and math — no outside model. Experimental owned-model voice: type /voice own to opt in for this session, /voice off to return to J5. Unsafe or slow drafts fall back to J5. Type /raw to talk directly to the untrained-for-chat 319M base (unverified); /jarvis returns to normal J5.')
BUILD=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ['web_server.py','worker.py','guard.py'])).hexdigest()[:16]
J5BUILD=hashlib.sha256(b''.join((J5/p).read_bytes() for p in ['j5/core.py','j5/acts.py','j5/model.py'])+(J5/'models/context_intent.joblib').read_bytes()).hexdigest()[:16]
SESS={};SESSION_LOCKS={};LOCK=threading.Lock();AUDIT_LOCK=threading.Lock();SWITCH=threading.Event();PORT=int(os.environ.get('J6_PORT','8100' if '--prewarm'in sys.argv else '8099'))
WORKER='http://127.0.0.1:'+os.environ.get('OWNVOICE_WORKER_PORT','8105')
OWN_HASH=os.environ.get('OWNVOICE_HASH','e04492bfb32322424c1baa8d854106c64dd187f6327f768fe40763454647aedf')
OWN_MODEL=os.environ.get('OWNVOICE_MODEL','own-medium-319M-step17681')

def ask_worker(prompt,seconds,raw=False):
 req=urllib.request.Request(WORKER+'/generate',data=json.dumps({'prompt':prompt,'max_new':60 if raw else 40,'seconds':seconds,'mode':'raw' if raw else 'guarded'}).encode(),headers={'Content-Type':'application/json'})
 # Absolute request budget includes J5 processing; local reads cannot run past 4sec.
 with urllib.request.urlopen(req,timeout=seconds+.25) as r:return json.load(r)
def make_prompt(st,turn):
 lines=['JARVIS is a brief conversational assistant. Reply with one short nonfactual greeting, acknowledgement or question. No facts, biography or promises.']
 # Only this session's last few social turns. No memory store, factual answers or teaching is sent to the model.
 for t in st.turns[-4:]:
  if t is turn:continue
  ok,_=eligible(t.user_raw,t)
  if ok:lines.extend(['User: '+t.user_raw[:180], 'JARVIS: '+t.response[:180]])
 lines.extend(['User: '+turn.user_raw[:350],'JARVIS:'])
 return '\n'.join(lines)
def diagnostics(t,st,voice,elapsed):
 return {'version':'JARVIS-5','build':BUILD,'wrapper':'JARVIS-6-ownvoice','j5_build':J5BUILD,'decision_trace':getattr(t,'j4_decision',{}),'context_trace':getattr(t,'j5_decision',{}),'answer_value':t.answer,'act':t.act,'intent':t.intent,'status':t.status,'decided_by':t.decided_by,'latency_ms':round(elapsed*1000,1),'provenance':t.provenance,'n11_shadow':t.shadow_n11,'profanity':J.style.enabled(st),'opinion_experiment':J.opinions_enabled,'response_source':'own-model' if voice.get('used') else ('J5-fallback' if voice.get('attempted') else 'J5'),'own_voice':voice}
def chat(message,sid):
 start=time.perf_counter()
 with LOCK:
  st=SESS.get(sid) or ConversationState();SESS[st.session_id]=st
  lock=SESSION_LOCKS.setdefault(st.session_id,threading.Lock())
 with lock:
  enabled=bool(st.focus.get('own_voice',False))
  command=message.strip().lower()
  if command in ['/voice own','/voice off','/raw','/jarvis']:
   mode={'/voice own':'guarded','/raw':'raw','/voice off':'off','/jarvis':'off'}[command]
   enabled=mode=='guarded';st.focus['own_voice']=enabled;st.focus['voice_mode']=mode
   reply={'raw':'[raw 319M] Raw base-model mode enabled for this session. Not chat-trained; replies are unverified and may be nonsense. Type /jarvis to return to normal J5.','guarded':'Experimental guarded own-model voice enabled for this session only. Facts still come from J5; unsafe or slow drafts fall back to J5.','off':'Own-model voice off. Normal J5 replies restored for this session.'}[mode]
   return {'session':st.session_id,'reply':reply,'diagnostics':{'version':'JARVIS-5','wrapper':'JARVIS-6-ownvoice','build':BUILD,'response_source':'session-control','latency_ms':round((time.perf_counter()-start)*1000,1),'own_voice':{'enabled':mode!='off','mode':mode,'attempted':False,'used':False,'reason':'session_control','model':OWN_MODEL}}}
  if st.focus.get('voice_mode')=='raw':
   history=st.focus.setdefault('raw_history',[])
   lines=[]
   for q,a in history[-3:]:lines.extend(['User: '+q[:350],'JARVIS: '+a[:800]])
   lines.extend(['User: '+message[:700],'JARVIS:'])
   v={'enabled':True,'mode':'raw','attempted':True,'used':False,'model':OWN_MODEL,'verified':False}
   text='';draft=None
   try:
    draft=ask_worker('\n'.join(lines),9.0,raw=True)
    if draft.get('sha256')!=OWN_HASH:raise ValueError('model fingerprint differs')
    v.update(generation_seconds=round(draft['seconds'],3),tokens=draft['tokens'],input_tokens=draft['input_tokens'],stop=draft['stop'],dtype=draft['dtype'])
    if draft.get('deadline_exceeded'):text='Model timed out (about 10 seconds). Try a shorter message.';v['reason']='timeout'
    elif draft['text']:text=draft['text'];v.update(used=True,reason='raw_unverified');history.append((message,text))
    else:text='(The model produced no reply.)';v['reason']='empty_model_output'
   except urllib.error.HTTPError as e:
    text='Model is busy. Try again in a moment.' if e.code==429 else 'Model worker unavailable. Type /jarvis for normal J5.';v['reason']='worker_http_'+str(e.code)
   except (TimeoutError, __import__('socket').timeout):text='Model timed out (about 10 seconds). Try a shorter message.';v['reason']='timeout'
   except Exception as e:text='Model worker unavailable. Type /jarvis for normal J5.';v['reason']='worker_'+type(e).__name__
   st.focus['raw_history']=history[-4:]
   response={'session':st.session_id,'reply':'[raw 319M] '+text,'diagnostics':{'version':'JARVIS-5','wrapper':'JARVIS-6-ownvoice','build':BUILD,'response_source':'own-model-raw' if v['used'] else 'raw-model-error','latency_ms':round((time.perf_counter()-start)*1000,1),'own_voice':v,'warning':'Unverified base continuation. J5 memory, verifier and actions are bypassed; no teaching or actions are performed.'}}
   with AUDIT_LOCK:
    with (LOG/'raw_audit.jsonl').open('a')as f:f.write(json.dumps({'session':st.session_id,'voice':v,'raw_output':draft,'reply':response['reply'],'seconds':time.perf_counter()-start})+'\n')
   return response
  with LOCK:
   J.state=st;t=J.chat(message);ok,reason=eligible(message,t)
   previous=st.turns[-2].response if len(st.turns)>1 else ''
   prompt=make_prompt(st,t) if enabled and ok else None
   plan=copy.deepcopy(getattr(t,'j4_decision',{}))
  v={'enabled':enabled,'attempted':False,'used':False,'reason':reason if enabled else 'off','model':OWN_MODEL}
  if prompt:
   v['attempted']=True;draft=None
   remaining=min(3.2,3.65-(time.perf_counter()-start))
   if remaining<=.1:v['reason']='http_budget_exhausted'
   else:
    try:
     draft=ask_worker(prompt,remaining)
     if draft.get('sha256')!=OWN_HASH:raise ValueError('model fingerprint differs')
     v.update(generation_seconds=round(draft['seconds'],3),tokens=draft['tokens'],input_tokens=draft['input_tokens'],stop=draft['stop'],dtype=draft['dtype'])
     approved,why=gate(draft['text'],previous)
     if time.perf_counter()-start>=3.9 or draft.get('deadline_exceeded'):approved=False;why='timeout'
     # The factual J5 verifier is not a semantic prover. Unknown/factual prose NEVER passes
     # this wrapper, even if its relevance heuristic passes. Only nonfactual grammar may pass.
     fact_check=verify(plan,draft['text'],[]) if plan else {'passed':False,'reasons':['missing question contract']}
     if approved:
      with LOCK:
       t.response=draft['text'];t.decided_by='own-model:319M:bounded_nonfactual'
       t.provenance=[{'module':'own-model-319M','provenance':'bounded_nonfactual_conversation','facts_asserted':False,'checkpoint_sha256':OWN_HASH}]
       c=st.focus['j5_context'];c['last_reply']=t.response;c['expected']=expectation(t.response,t.act);c['expected']['topic']=c.get('topic')
       t.j5_decision['expected_after']=copy.deepcopy(c['expected'])
      v.update(used=True,reason=why,j5_verifier='not_applicable_no_factual_claims',claim_gate='only_bounded_nonfactual_grammar')
     else:v.update(reason=why,j5_verifier={'passed':fact_check['passed'],'reasons':fact_check['reasons']},claim_gate='blocked_even_if_relevance_check_passes')
    except Exception as e:v['reason']='worker_'+type(e).__name__
   audit={'session':st.session_id,'turn':t.turn_id,'voice':v,'draft':draft,'final_reply':t.response,'seconds':time.perf_counter()-start}
   with AUDIT_LOCK:
    with (LOG/'voice_audit.jsonl').open('a') as f:f.write(json.dumps(audit,default=str)+'\n')
  return {'session':st.session_id,'reply':t.response,'diagnostics':diagnostics(t,st,v,time.perf_counter()-start)}
class H(BaseHTTPRequestHandler):
 def send(self,code,obj,ctype='application/json'):
  body=(json.dumps(obj,default=str) if not isinstance(obj,str) else obj).encode()
  self.send_response(code);self.send_header('Content-Type',ctype);self.send_header('Cache-Control','no-store, max-age=0');self.send_header('X-Jarvis-Build',BUILD);self.send_header('Content-Length',str(len(body)));self.end_headers()
  try:self.wfile.write(body)
  except (BrokenPipeError,ConnectionResetError):pass
 def do_GET(self):
  if self.path=='/health':return self.send(200,{'version':'JARVIS-5','ready':True,'build':BUILD,'j5_build':J5BUILD,'wrapper':'JARVIS-6-ownvoice','variant':J.diag['j4']['variant'],**J.diag,'opinions_enabled':J.opinions_enabled,'public_default_profanity':False,'own_voice':{'default':'off','opt_in':'/voice own','opt_out':'/voice off or /jarvis','raw_opt_in':'/raw','raw_warning':'unverified base model, not chat-trained','raw_max_new':60,'raw_http_budget_seconds':10,'model':OWN_MODEL,'checkpoint_sha256':OWN_HASH,'factual_generation':False,'max_new':40,'http_budget_seconds':4}})
  if self.path=='/sources':return self.send(200,(J5/'data/SOURCES.md').read_text()+'\nExperimental owned 319M voice, trained from scratch by Lanner. Only opt-in bounded nonfactual text may pass; raw drafts never exposed in diagnostics.\n','text/plain; charset=utf-8')
  return self.send(200,PAGE,'text/html; charset=utf-8')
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
 def log_message(self,*a):pass
class Server(ThreadingHTTPServer):allow_reuse_address=True
signal.signal(signal.SIGUSR1,lambda *a:SWITCH.set())
if __name__=='__main__':
 while True:
  server=Server(('127.0.0.1',PORT),H);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();print(f'READY J5 ownvoice wrapper port={PORT} build={BUILD}',flush=True)
  SWITCH.wait();SWITCH.clear();server.shutdown();server.server_close();thread.join();PORT=8099
