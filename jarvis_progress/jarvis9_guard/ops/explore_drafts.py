"""EXPLORATORY ONLY (not a gate, decided AFTER the frozen run showed 0 drafts completed under box CPU load):
regenerate the exact C9 grounded prompts for every attempted turn with NO time budget (same weights, KV cache, sampling,
seed and 16-token cap as worker9), then apply the frozen guard9.check. Measures guard9 behaviour on real drafts."""
import os,sys,json,time
os.environ.update(J8_CKPT='/workspace/jarvis/checkpoints/medium_sft_800/best.pt',J8_HASH='7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623',J8_STEP='800',J8_MODEL='own-medium-319M-sft800')
sys.path.insert(0,'/workspace/jarvis/jarvis9_guard');import worker9 as W,guard9
from guard9 import guard8
rows=json.load(open('/workspace/jarvis/jarvis9_guard/logs/eval_C9.json'))['rows'];out=[]
def prompt(prev,q,stack):
 hist=[]
 for pq,pr in prev[-2:]:hist+=['USER: '+pq[:160],'JARVIS: '+guard8.strip_cite(pr)[:200]]
 return 'FACTS:\n'+guard8.strip_cite(stack)[:600]+'\n'+(('HISTORY:\n'+'\n'.join(hist)+'\n') if hist else '')+'USER:\n'+q[:350]+'\nJARVIS:\n'
sess={}
for r in rows:
 prev=sess.setdefault(r['id'],[]);v=r['own_voice'] or {}
 if v.get('attempted'):
  p=prompt(prev,r['q'],v['stack_reply']);t=time.perf_counter();g=W.generate({'prompt':p,'mode':'grounded','seconds':3.2,'max_new':16}) if False else None
  ids=([1]+W.T.encode(p,add_eos=False))[-440:];import torch,hashlib
  seed=int(hashlib.sha256(p.encode()).hexdigest()[:8],16);torch.manual_seed(seed);past=None;inp=torch.tensor([ids]);new=[];stop='max_tokens'
  with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
   for _ in range(16):
    lg,past=W.fwd(inp,past);s=lg.float()/.65;s[:,[0,2]]=float('-inf');vv,_=torch.topk(s,40);s[s<vv[:,[-1]]]=float('-inf')
    nxt=int(torch.multinomial(torch.softmax(s,-1),1))
    if nxt==1:stop='eos';break
    new.append(nxt);inp=torch.tensor([[nxt]])
    if '\n' in W.T.decode(new):stop='newline';break
  text=W.T.decode(new).strip().split('\n',1)[0].strip();el=time.perf_counter()-t
  ok,why=(False,'truncated:max_tokens') if stop=='max_tokens' else guard9.check(text,v['stack_reply'],r['q'],r['act'],r['answer_value'],prev[-1][1] if prev else '')
  g8=guard8.check(text,v['stack_reply'],r['q'],r['act'],r['answer_value'],prev[-1][1] if prev else '',0.0)
  out.append({'id':r['id'],'turn':r['turn'],'q':r['q'],'act':r['act'],'stack_reply':v['stack_reply'],'draft':text,'stop':stop,'tokens':len(new),'seconds':round(el,2),'guard9':[ok,why],'guard8_alone':list(g8)});print(json.dumps(out[-1]),flush=True)
 prev.append((r['q'],r['reply']))
json.dump(out,open('/workspace/jarvis/jarvis9_guard/logs/explore_drafts.json','w'),indent=1)
