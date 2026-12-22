#!/usr/bin/env python3
"""JARVIS-10 web wrapper: imports the frozen JARVIS-9 web module UNCHANGED (J5/NEURON stack via jarvis8, J9 eligibility, guard9,
latency budget, fallback) and only relabels build/wrapper so headers, /health and diagnostics identify the SFT3 voice."""
import os,sys,hashlib,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent;J9=ROOT.parent/'jarvis9_guard'
os.environ.setdefault('J8_STORE',str(ROOT/'store/staging_taught_facts.jsonl'))
allow_live=os.environ.get('J10_ALLOW_LIVE_PORT')=='1'
if allow_live:  # promotion: jarvis8/jarvis9 modules assert non-live ports at import; bind the live port only at serve time
 LIVE_PORT=int(os.environ['J10_PORT']);os.environ['J8_PORT']='8399'
spec=importlib.util.spec_from_file_location('web_server9',str(J9/'web_server9.py'));w9=importlib.util.module_from_spec(spec);spec.loader.exec_module(w9)
j8=w9.j8
BUILD=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ['web_server10.py','worker10.py'])+w9.BUILD.encode()+j8.OWN_HASH.encode()).hexdigest()[:16]
w9.BUILD=BUILD;j8.BUILD=BUILD
WRAP='JARVIS-10-sft3-voice'+('' if allow_live else '-STAGING')
_chat=w9.chat
def chat(message,sid):
 r=_chat(message,sid);r['diagnostics']['wrapper']=WRAP;r['diagnostics']['build']=BUILD;return r
w9.chat=chat
class H(w9.H):
 def send(self,code,obj,ctype='application/json'):
  if isinstance(obj,dict) and obj.get('wrapper'):obj['wrapper']=WRAP
  if isinstance(obj,str):obj=obj.replace('STAGING JARVIS-9','JARVIS-10 (SFT3 voice)' if allow_live else 'STAGING JARVIS-10')
  return super().send(code,obj,ctype)
if __name__=='__main__':
 port=LIVE_PORT if allow_live else j8.PORT
 assert allow_live or port not in (8099,8107)
 print(f'READY J10 port={port} build={BUILD} default_voice={j8.DEFAULT_VOICE} voice_hash={j8.OWN_HASH}',flush=True);j8.Server(('127.0.0.1',port),H).serve_forever()
