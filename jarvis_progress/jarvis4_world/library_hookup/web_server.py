#!/usr/bin/env python3
"""J4 HTTP service. Prewarm on 8100, SIGUSR1 -> rebind same loaded engine on 8099.
Public identity is not available to this backend, so profanity defaults OFF for everyone."""
import os,sys,json,threading,signal,time,hashlib
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from hook.core import Jarvis4Library
from jarvis1.state import ConversationState
from jarvis1.orchestrator import trace_dict
ROOT=Path(__file__).resolve().parent
J=Jarvis4Library(shadow_n11=True,store_path=os.environ.get('J4_STORE') or ROOT/'store/taught_facts.jsonl',opinions_enabled=os.environ.get('J4_OPINIONS','0')=='1',mode=os.environ.get('J4_HOOK_MODE','strict'),log_dir=ROOT/'logs/live',profanity=False)
BUILD=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ['hook/core.py','hook/retrieval.py','knowledge/typed_cards.jsonl'])+(ROOT/'knowledge/SUMMARY.json').read_bytes()).hexdigest()[:16]
SESS={};LOCK=threading.Lock();SWITCH=threading.Event();PORT=int(os.environ.get('J4_PORT','8100' if '--prewarm'in sys.argv else '8099'))
PAGE='''<!doctype html><meta charset="utf-8"><title>JARVIS-4</title><style>body{font:16px system-ui;max-width:800px;margin:2em auto;padding:1em}#log div{margin:.7em 0;white-space:pre-wrap}.user{color:#666}.bot{color:#087}.diag{font-size:12px;color:#777}input{font:inherit;width:75%}</style><h2>JARVIS-4</h2><p id="version">Checking server version…</p><p>Verified offline library, local math, conversation — no outside model. Facts, opinions and things you teach me stay separate. <a href="/sources">Sources &amp; licenses</a></p><p>Clean mode by default. Type /spicy for playful language, or /clean to switch back.</p><div id="log"></div><form id="f"><input id="m" autofocus maxlength="1500" autocomplete="off"><button>Send</button><label><input type="checkbox" id="dbg" style="width:auto">Details</label></form><script>fetch('/health',{cache:'no-store'}).then(r=>r.json()).then(h=>document.getElementById('version').textContent=h.version+' · '+h.variant+' · build '+h.build);let sid=sessionStorage.getItem('jarvis_session')||'';function add(cls,s){const d=document.createElement('div');d.className=cls;d.textContent=s;log.appendChild(d)}f.onsubmit=async e=>{e.preventDefault();let t=m.value;if(!t)return;m.value='';add('user','you: '+t);try{const r=await(await fetch('/api/chat',{cache:'no-store',method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session:sid,message:t})})).json();sid=r.session;sessionStorage.setItem('jarvis_session',sid);add('bot','jarvis: '+r.reply);if(dbg.checked)add('diag',JSON.stringify(r.diagnostics,null,2));}catch(e){add('diag','Request failed; please try again.')}window.scrollTo(0,1e9)}</script>'''
class H(BaseHTTPRequestHandler):
 def send(self,code,body,ctype='application/json'):
  b=body.encode() if isinstance(body,str) else body;self.send_response(code);self.send_header('Content-Type',ctype);self.send_header('Cache-Control','no-store, max-age=0');self.send_header('X-Jarvis-Build',BUILD);self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_GET(self):
  if self.path=='/health':return self.send(200,json.dumps({'version':'JARVIS-4','ready':True,'build':BUILD,'variant':J.diag['j4']['variant'],**J.diag,'opinions_enabled':J.opinions_enabled,'public_default_profanity':False}))
  if self.path=='/sources':return self.send(200,(ROOT/'knowledge/SOURCES.md').read_text(),'text/plain; charset=utf-8')
  return self.send(200,PAGE,'text/html; charset=utf-8')
 def do_POST(self):
  if self.path!='/api/chat':return self.send(404,'{}')
  try:
   n=int(self.headers.get('Content-Length',0))
   if n>12000:return self.send(413,'{"error":"request too large"}')
   b=json.loads(self.rfile.read(n) or '{}')
   with LOCK:
    st=SESS.get(b.get('session')) or ConversationState();SESS[st.session_id]=st;J.state=st;t=J.chat(str(b.get('message',''))[:1500]);d=trace_dict(t)
   diag={'version':'JARVIS-4','build':BUILD,'decision_trace':getattr(t,'j4_decision',{}),'act':t.act,'intent':t.intent,'status':t.status,'decided_by':t.decided_by,'latency_ms':round(t.latency_ms,1),'answer_value':t.answer,'provenance':t.provenance,'n11_shadow':t.shadow_n11,'profanity':J.style.enabled(st),'opinion_experiment':J.opinions_enabled}
   return self.send(200,json.dumps({'session':st.session_id,'reply':t.response,'diagnostics':diag},default=str))
  except Exception as e:return self.send(500,json.dumps({'error':type(e).__name__,'reply':'Something went wrong; please rephrase.'}))
 def log_message(self,*a):pass
class Server(ThreadingHTTPServer):allow_reuse_address=True
signal.signal(signal.SIGUSR1,lambda *a:SWITCH.set())
if __name__=='__main__':
 while True:
  server=Server(('127.0.0.1',PORT),H);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();print(f'READY JARVIS-4 port={PORT} opinions={J.opinions_enabled}',flush=True)
  SWITCH.wait();SWITCH.clear();server.shutdown();server.server_close();thread.join();PORT=8099
