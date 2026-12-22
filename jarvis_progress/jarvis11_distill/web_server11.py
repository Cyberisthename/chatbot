#!/usr/bin/env python3
"""JARVIS-11 DISTILL-4 D12 staging web wrapper.
Imports the frozen JARVIS-9 web module UNCHANGED (J5/NEURON stack, J9 eligibility,
guard9, 0.40 s gen / 0.62 s total budget, fallback) and only relabels build/wrapper.
Staging ports only; never binds 8099/8107; never touches ngrok."""
import os,sys,hashlib,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent;J9=ROOT.parent/'jarvis9_guard'
os.environ.setdefault('J8_PORT','8499')
os.environ.setdefault('J8_WORKER_PORT','8498')
os.environ.setdefault('J8_STORE',str(ROOT/'store/staging_taught_facts.jsonl'))
port=os.environ['J8_PORT'];wport=os.environ['J8_WORKER_PORT']
assert port not in ('8099','8107','8199') and wport not in ('8099','8107','8198','8105','8106')
spec=importlib.util.spec_from_file_location('web_server9',str(J9/'web_server9.py'));w9=importlib.util.module_from_spec(spec);spec.loader.exec_module(w9)
j8=w9.j8
BUILD=hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in ['web_server11.py','worker11.py'])+w9.BUILD.encode()+j8.OWN_HASH.encode()).hexdigest()[:16]
w9.BUILD=BUILD;j8.BUILD=BUILD
WRAP='JARVIS-11-d12-voice-STAGING'
_chat=w9.chat
def chat(message,sid):
 r=_chat(message,sid);r['diagnostics']['wrapper']=WRAP;r['diagnostics']['build']=BUILD;return r
w9.chat=chat
class H(w9.H):
 def send(self,code,obj,ctype='application/json'):
  if isinstance(obj,dict) and obj.get('wrapper'):obj['wrapper']=WRAP
  if isinstance(obj,str):obj=obj.replace('STAGING JARVIS-9','STAGING JARVIS-11')
  return super().send(code,obj,ctype)
if __name__=='__main__':
 port=j8.PORT
 assert port not in (8099,8107)
 print(f'READY J11 port={port} build={BUILD} default_voice={j8.DEFAULT_VOICE} voice_hash={j8.OWN_HASH}',flush=True);j8.Server(('127.0.0.1',port),H).serve_forever()
