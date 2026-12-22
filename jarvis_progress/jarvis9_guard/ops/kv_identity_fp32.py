"""fp32 (no autocast) check that the KV-cached path is mathematically the same function as the frozen full forward."""
import os,sys,json
os.environ.update(J8_CKPT='/workspace/jarvis/checkpoints/medium_sft_800/best.pt',J8_HASH='7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623',J8_STEP='800',J8_MODEL='own-medium-319M-sft800')
sys.path.insert(0,'/workspace/jarvis/jarvis9_guard');import worker9 as W,torch
p='FACTS:\nWelcome back. What are we working on?\nUSER:\nim back\nJARVIS:\n'
ids=[1]+W.T.encode(p,add_eos=False);seq=list(ids);past=None;inp=torch.tensor([ids]);d=[]
with torch.inference_mode():
 for s in range(6):
  lc,past=W.fwd(inp,past);lf,_=W.M(torch.tensor([seq]));lf=lf[:,-1,:]
  d.append(float((lc-lf).abs().max()));nxt=int(lf.argmax());seq.append(nxt);inp=torch.tensor([[nxt]])
print(json.dumps({'fp32_max_abs_logit_diff_per_step':d,'logit_scale':float(lf.abs().max())}))
