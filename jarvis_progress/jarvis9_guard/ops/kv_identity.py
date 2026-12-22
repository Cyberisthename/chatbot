"""Verify KV-cached forward == frozen full forward (numerics + greedy/sampled tokens) and time it. Prompts are generic, not eval items."""
import os,sys,time,json
os.environ.update(J8_CKPT='/workspace/jarvis/checkpoints/medium_sft_800/best.pt',J8_HASH='7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623',J8_STEP='800',J8_MODEL='own-medium-319M-sft800')
sys.path.insert(0,'/workspace/jarvis/jarvis9_guard');import worker9 as W,torch
P=['FACTS:\nThe weather report says it may rain.\nUSER:\nshould I bring an umbrella\nJARVIS:\n','FACTS:\nWelcome back. What are we working on?\nUSER:\nim back\nJARVIS:\n']
res=[]
for p in P:
 ids=[1]+W.T.encode(p,add_eos=False);x=torch.tensor([ids]);past=None;inp=x;seq=list(ids);diffs=[];agree=0
 with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
  for s in range(12):
   lc,past=W.fwd(inp,past);lf,_=W.M(torch.tensor([seq]));lf=lf[:,-1,:]
   diffs.append(float((lc.float()-lf.float()).abs().max()));agree+=int(lc.argmax()==lf.argmax())
   nxt=int(lf.argmax());seq.append(nxt);inp=torch.tensor([[nxt]])
 t=time.perf_counter();r=W.generate({'prompt':p,'mode':'grounded','seconds':3.0});full=time.perf_counter()-t
 res.append({'prompt_tokens':len(ids),'max_abs_logit_diff':max(diffs),'argmax_agree':f'{agree}/12','gen':r['text'],'tokens':r['tokens'],'stop':r['stop'],'seconds':round(r['seconds'],3),'per_token_s':round(r['seconds']/max(1,r['tokens']),3)})
print(json.dumps(res,indent=1))
