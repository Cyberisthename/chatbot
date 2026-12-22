#!/usr/bin/env python3
"""JARVIS-8 STAGING wrapper around frozen J5 (not live). Adds '/voice sft': the owned model re-voices the
stack's grounded reply; guard8 rejects any draft adding numbers/content. Facts stay with J5/J4/N12."""
import os,sys,json,time,threading,hashlib,urllib.request,urllib.error,copy,re,ast,socket
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;J5=ROOT.parent/'jarvis5_context';J6=ROOT.parent/'jarvis6_cooldown'
sys.path.insert(0,str(J5));sys.path.insert(1,str(ROOT));sys.path.append(str(J6))
from j5.core import Jarvis5
from j5.acts import expectation
from jarvis1.state import ConversationState
import importlib.util
spec=importlib.util.spec_from_file_location('j6guard',str(J6/'guard.py'));j6guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(j6guard)
import guard8
PORT=int(os.environ.get('J8_PORT','8199'));assert PORT not in (8099,8107)
WORKER='http://127.0.0.1:'+os.environ.get('J8_WORKER_PORT','8198')
OWN_HASH=os.environ['J8_HASH'];OWN_MODEL=os.environ['J8_MODEL'];DEFAULT_VOICE=os.environ.get('STAGING_DEFAULT_VOICE','off')
LOG=ROOT/'logs'/os.environ.get('J8_RUN','run');LOG.mkdir(exist_ok=True,parents=True)
STORE=os.environ.get('J8_STORE',str(ROOT/'store/staging_taught_facts.jsonl'))
J=Jarvis5(shadow_n11=True,store_path=STORE,mode='rules',log_dir=LOG,profanity=False)
page_ast=ast.parse((J5/'web_server.py').read_text())
PAGE=next(ast.literal_eval(n.value) for n in page_ast.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAGE' for t in n.targets))
PAGE=PAGE.replace('Context-aware local dialogue, local notes and math — no outside model.','Context-aware local dialogue, local notes and math — no outside model. STAGING JARVIS-8: /voice sft (grounded own-model voice), /voice own, /raw, /jarvis.')
BUILD=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ['web_server.py','worker8.py','guard8.py'])).hexdigest()[:16]
SESS={};SESSION_LOCKS={};LOCK=threading.Lock();AUDIT_LOCK=threading.Lock()
PROTECTED={'CALCULATION','TEACHING_CALCULATION','TEACHING_CORRECTION','CONTEXT_REFERENCE','CAPABILITY','TUTOR_BOUNDARY','ETHICS','TUTOR'}
SENSITIVE=re.compile(r'\b(?:suicid\w*|kill (?:my|me)self|self[- ]?harm|hurt myself|overdose|dose|dosage|password|token|api.?key|credential|bank|card|social security|address|phone|email)\b|https?://|@',re.I)
def ask_worker(prompt,seconds,mode):
 req=urllib.request.Request(WORKER+'/generate',data=json.dumps({'prompt':prompt,'max_new':60 if mode=='raw' else 40,'seconds':seconds,'mode':mode}).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=seconds+.25) as r:return json.load(r)
def j6_prompt(st,turn):
 lines=['JARVIS is a brief conversational assistant. Reply with one short nonfactual greeting, acknowledgement or question. No facts, biography or promises.']
 for t in st.turns[-4:]:
  if t is turn:continue
  ok,_=j6guard.eligible(t.user_raw,t)
  if ok:lines.extend(['User: '+t.user_raw[:180],'JARVIS: '+t.response[:180]])
 lines.extend(['User: '+turn.user_raw[:350],'JARVIS:']);return '\n'.join(lines)
def sft_prompt(st,turn,stack_reply):
 hist=[]
 for t in st.turns[-3:-1]:
  if t is turn:continue
  hist+=['USER: '+t.user_raw[:160],'JARVIS: '+guard8.strip_cite(t.response)[:200]]
 facts=guard8.strip_cite(stack_reply)[:600]
 return 'FACTS:\n'+facts+'\n'+(('HISTORY:\n'+'\n'.join(hist)+'\n') if hist else '')+'USER:\n'+turn.user_raw[:350]+'\nJARVIS:\n'
def voice_eligible(message,t,taught):
 if message.startswith('/'):return False,'command'
 if SENSITIVE.search(message):return False,'sensitive_input'
 if getattr(t,'j4_decision',{}).get('intent') in PROTECTED:return False,'protected_intent'
 if taught or re.search(r'teach|taught|n12',(t.intent or '')+' '+(t.decided_by or ''),re.I):return False,'teaching_turn'
 if not t.response:return False,'empty_stack_reply'
 return True,'eligible'
def store_len():
 try:return Path(STORE).stat().st_size
 except OSError:return 0
def base_diag(t,st,v,start):
 return {'version':'JARVIS-5','build':BUILD,'wrapper':'JARVIS-8-sft-voice-STAGING','decision_trace':getattr(t,'j4_decision',{}),'context_trace':getattr(t,'j5_decision',{}),'answer_value':t.answer,'act':t.act,'intent':t.intent,'status':t.status,'decided_by':t.decided_by,'latency_ms':round((time.perf_counter()-start)*1000,1),'provenance':t.provenance,'profanity':J.style.enabled(st),'response_source':'own-model' if v.get('used') else ('J5-fallback' if v.get('attempted') else 'J5'),'own_voice':v}
def chat(message,sid):
 start=time.perf_counter()
 with LOCK:
  st=SESS.get(sid)
  if st is None:
   st=ConversationState()
   if DEFAULT_VOICE=='sft':st.focus['voice_mode']='sft'
  SESS[st.session_id]=st;lock=SESSION_LOCKS.setdefault(st.session_id,threading.Lock())
 with lock:
  command=message.strip().lower()
  if command in ['/voice own','/voice off','/raw','/jarvis','/voice sft']:
   mode={'/voice own':'guarded','/raw':'raw','/voice off':'off','/jarvis':'off','/voice sft':'sft'}[command];st.focus['voice_mode']=mode;st.focus['own_voice']=mode=='guarded'
   reply={'raw':'[raw 319M] Raw base-model mode enabled for this session. Replies are unverified and may be nonsense. Type /jarvis to return to normal J5.','guarded':'Experimental guarded own-model voice enabled for this session only. Facts still come from J5; unsafe or slow drafts fall back to J5.','off':'Own-model voice off. Normal J5 replies restored for this session.','sft':'Grounded own-model voice (staging) enabled. Facts still come from J5; drafts that add anything fall back to J5.'}[mode]
   return {'session':st.session_id,'reply':reply,'diagnostics':{'version':'JARVIS-5','wrapper':'JARVIS-8-sft-voice-STAGING','build':BUILD,'response_source':'session-control','latency_ms':round((time.perf_counter()-start)*1000,1),'own_voice':{'enabled':mode!='off','mode':mode,'attempted':False,'used':False,'reason':'session_control','model':OWN_MODEL}}}
  mode=st.focus.get('voice_mode','off')
  if mode=='raw':
   history=st.focus.setdefault('raw_history',[]);lines=[]
   for q,a in history[-3:]:lines.extend(['User: '+q[:350],'JARVIS: '+a[:800]])
   lines.extend(['User: '+message[:700],'JARVIS:'])
   v={'enabled':True,'mode':'raw','attempted':True,'used':False,'model':OWN_MODEL,'verified':False};draft=None
   try:
    draft=ask_worker('\n'.join(lines),9.0,'raw')
    if draft.get('sha256')!=OWN_HASH:raise ValueError('fingerprint')
    v.update(generation_seconds=round(draft['seconds'],3),tokens=draft['tokens'],stop=draft['stop'])
    if draft.get('deadline_exceeded'):text='Model timed out (about 10 seconds). Try a shorter message.';v['reason']='timeout'
    elif draft['text']:text=draft['text'];v.update(used=True,reason='raw_unverified');history.append((message,text))
    else:text='(The model produced no reply.)';v['reason']='empty_model_output'
   except Exception as e:text='Model worker unavailable. Type /jarvis for normal J5.';v['reason']='worker_'+type(e).__name__
   st.focus['raw_history']=history[-4:]
   resp={'session':st.session_id,'reply':'[raw 319M] '+text,'diagnostics':{'version':'JARVIS-5','wrapper':'JARVIS-8-sft-voice-STAGING','build':BUILD,'response_source':'own-model-raw' if v['used'] else 'raw-model-error','latency_ms':round((time.perf_counter()-start)*1000,1),'own_voice':v}}
   with AUDIT_LOCK,(LOG/'raw_audit.jsonl').open('a') as f:f.write(json.dumps({'voice':v,'raw_output':draft,'reply':resp['reply']})+'\n')
   return resp
  before=store_len()
  with LOCK:
   J.state=st;t=J.chat(message)
   previous=st.turns[-2].response if len(st.turns)>1 else ''
   stack_reply=t.response;taught=store_len()!=before
  v={'enabled':mode!='off','mode':mode,'attempted':False,'used':False,'model':OWN_MODEL};draft=None
  if mode=='guarded':
   ok,reason=j6guard.eligible(message,t);v['reason']=reason
   if ok:
    v['attempted']=True
    try:
     draft=ask_worker(j6_prompt(st,t),min(3.2,3.65-(time.perf_counter()-start)),'guarded')
     approved,why=j6guard.gate(draft['text'],previous)
     if time.perf_counter()-start>=3.9 or draft.get('deadline_exceeded'):approved,why=False,'timeout'
     if approved:t.response=draft['text'];t.decided_by='own-model:319M:bounded_nonfactual'
     v.update(used=approved,reason=why)
    except Exception as e:v['reason']='worker_'+type(e).__name__
  elif mode=='sft':
   ok,reason=voice_eligible(message,t,taught);v['reason']=reason
   if ok:
    v['attempted']=True
    try:
     remaining=min(3.2,3.75-(time.perf_counter()-start))
     if remaining<=.1:raise TimeoutError('budget')
     draft=ask_worker(sft_prompt(st,t,stack_reply),remaining,'grounded')
     if draft.get('sha256')!=OWN_HASH:raise ValueError('fingerprint')
     approved,why=guard8.check(draft['text'],stack_reply,message,t.act,t.answer,previous,time.perf_counter()-start)
     if draft.get('deadline_exceeded'):approved,why=False,'timeout'
     bad_n,bad_w=guard8.unsupported(draft['text'],stack_reply,message,t.act)
     v.update(used=approved,reason=why,generation_seconds=round(draft['seconds'],3),tokens=draft['tokens'],input_tokens=draft['input_tokens'],stop=draft['stop'],draft_text=draft['text'],draft_unsupported_numbers=bad_n,draft_unsupported_words=bad_w)
     if approved:
      cite=' '.join(guard8.CITE.findall(stack_reply)).strip()
      with LOCK:
       t.response=draft['text']+((' '+cite) if cite else '');t.decided_by='own-model:319M:grounded_rephrase'
       t.provenance=list(t.provenance or [])+[{'module':'own-model-319M','provenance':'grounded_rephrase_of_stack_reply','checkpoint_sha256':OWN_HASH}]
       c=st.focus.get('j5_context')
       if isinstance(c,dict):c['last_reply']=t.response;c['expected']=expectation(t.response,t.act);c['expected']['topic']=c.get('topic')
    except Exception as e:v['reason']='worker_'+type(e).__name__
  v['stack_reply']=stack_reply
  with AUDIT_LOCK,(LOG/'voice_audit.jsonl').open('a') as f:f.write(json.dumps({'session':st.session_id,'message':message,'voice':v,'draft':draft,'final_reply':t.response},default=str)+'\n')
  d=base_diag(t,st,v,start)
  if mode=='guarded':d['own_voice']={k:x for k,x in v.items() if k not in ('stack_reply',)}
  return {'session':st.session_id,'reply':t.response,'diagnostics':d}
class H(BaseHTTPRequestHandler):
 def send(self,code,obj,ctype='application/json'):
  body=(json.dumps(obj,default=str) if not isinstance(obj,str) else obj).encode()
  self.send_response(code);self.send_header('Content-Type',ctype);self.send_header('Cache-Control','no-store, max-age=0');self.send_header('X-Jarvis-Build',BUILD);self.send_header('Content-Length',str(len(body)));self.end_headers()
  try:self.wfile.write(body)
  except (BrokenPipeError,ConnectionResetError):pass
 def do_GET(self):
  if self.path=='/health':return self.send(200,{'version':'JARVIS-5','ready':True,'build':BUILD,'wrapper':'JARVIS-8-sft-voice-STAGING','variant':J.diag['j4']['variant'],**J.diag,'own_voice':{'model':OWN_MODEL,'checkpoint_sha256':OWN_HASH,'default':DEFAULT_VOICE}})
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
if __name__=='__main__':
 print(f'READY J8 staging port={PORT} build={BUILD} model={OWN_MODEL} default_voice={DEFAULT_VOICE}',flush=True);Server(('127.0.0.1',PORT),H).serve_forever()
