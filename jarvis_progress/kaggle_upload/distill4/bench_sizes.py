"""CPU speed benchmark for D12 (and D8 control) using the EXACT worker9 KV-cache fwd path (4 threads). Same method as jarvis11_distill/bench/bench_sizes.py."""
import os,sys,time,json
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,'/workspace/jarvis_kaggle')
import torch,torch.nn.functional as F
from model.transformer import JarvisTransformer,count_parameters
torch.set_num_threads(4);torch.set_num_interop_threads(1)
def make_fwd(M):
 def fwd(ids,past):
  B,Tn=ids.shape;p0=0 if past is None else past[0][0].shape[2]
  x=M.tok_emb(ids)+M.pos_emb(torch.arange(p0,p0+Tn));new=[]
  for i,b in enumerate(M.blocks):
   a=b.attn;h=b.ln1(x)
   q=a.q_proj(h).view(B,Tn,a.n_heads,a.head_dim).transpose(1,2)
   k=a.k_proj(h).view(B,Tn,a.n_heads,a.head_dim).transpose(1,2)
   v=a.v_proj(h).view(B,Tn,a.n_heads,a.head_dim).transpose(1,2)
   if past is not None:k=torch.cat([past[i][0],k],2);v=torch.cat([past[i][1],v],2)
   new.append((k,v));o=F.scaled_dot_product_attention(q,k,v,is_causal=past is None and Tn>1)
   x=x+a.o_proj(o.transpose(1,2).contiguous().view(B,Tn,a.d_model));x=x+b.mlp(b.ln2(x))
  return M.lm_head(M.ln_f(x[:,-1:,:]))[:,-1,:],new
 return fwd
C={'P8_d1024_L8_control':dict(d_model=1024,n_layers=8,n_heads=16,d_ff=4096),
 'P12_d1024_L12':dict(d_model=1024,n_layers=12,n_heads=16,d_ff=4096)}
res={}
for name,a in C.items():
 torch.manual_seed(0);M=JarvisTransformer(vocab_size=16000,attn='plain',max_seq_len=512,**a).eval();fwd=make_fwd(M)
 out={'params':count_parameters(M,False)}
 for dt in ['bf16','fp32']:
  for L in [40,100]:
   runs=[]
   for rep in range(4):
    ctx=torch.autocast('cpu',dtype=torch.bfloat16) if dt=='bf16' else torch.autocast('cpu',enabled=False)
    with torch.inference_mode(),ctx:
     t0=time.perf_counter();lg,past=fwd(torch.randint(3,16000,(1,L)),None);t1=time.perf_counter();n=0
     inp=torch.tensor([[int(lg.argmax())]])
     while n<20:
      lg,past=fwd(inp,past);inp=torch.tensor([[int(lg.float().argmax())]]);n+=1
     t2=time.perf_counter()
    runs.append((t1-t0,(t2-t1)/n))
   runs=runs[1:]  # drop warm-up
   pre=sorted(r[0] for r in runs)[len(runs)//2];per=sorted(r[1] for r in runs)[len(runs)//2]
   out[f'{dt}_L{L}']={'prefill_s':round(pre,4),'s_per_token':round(per,4),'tokens_per_s':round(1/per,1),'tokens_in_0.40s':int(max(0,(0.40-pre)/per))}
 res[name]=out;print(name,json.dumps(out),flush=True);del M
json.dump(res,open('bench_results.json','w'),indent=1)
