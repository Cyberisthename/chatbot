import os,sys,json,math,time,random,hashlib,shutil,gc,traceback,platform
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
os.environ['TOKENIZERS_PARALLELISM']='false'
START_WALL=time.monotonic()

RUN_TRAINING = False  # True only for separately approved Stage-2 launch.
LOCAL_CPU_PREFLIGHT = True  # Cannot enable training on CPU.
INPUT_ROOT = Path('/workspace/jarvis/kaggle_upload/sft_test_inputs')
OUTPUT = Path('/workspace/jarvis/kaggle_upload/sft_local_preflight')
HOURS = 3.75  # TOTAL stage cap; 10 min reserve. Ends earlier after <=2 passes or early stopping.
EPOCHS = 2
BATCH = 2
ACCUM = 16
CTX = 512
LR = 3e-5
SEED = 42
EXPECTED_SFT_MANIFEST = 'b76a0779d152bb00f8413ba7dd3f6dffa93161bdccb72d32b4afdfbe050fb637'

"""Plain and quantum-inspired multi-head attention (PyTorch).

Quantum path: asymmetric complex unitaries on Q vs K, softmax on Re(scores).
Classical GPU/CPU simulation — not quantum hardware.
"""


import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PlainMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim**-0.5

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # Prefer fused SDPA when available (faster on GPU)
        if hasattr(F, "scaled_dot_product_attention") and attn_mask is None:
            # causal via is_causal
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=self.dropout.p if self.training else 0.0, is_causal=True
            )
        else:
            scores = (q @ k.transpose(-2, -1)) * self.scale
            causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            scores = scores.masked_fill(~causal, float("-inf"))
            if attn_mask is not None:
                scores = scores.masked_fill(attn_mask == 0, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = self.dropout(weights)
            out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)



"""JarvisTransformer — GPT-2-like with plain or quantum attention."""


import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint




class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        attn: str = "plain",
        dropout: float = 0.0,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        if attn == "quantum":
            raise ValueError("Only owned plain attention is supported in this continuation")
        else:
            self.attn = PlainMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.mlp = MLP(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class JarvisTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        d_ff: int = 3072,
        max_seq_len: int = 512,
        attn: str = "plain",
        dropout: float = 0.0,
        tie_weights: bool = True,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        assert attn == "plain"
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.attn_mode = attn
        self.gradient_checkpointing = gradient_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                Block(d_model, n_heads, d_ff, attn=attn, dropout=dropout, layer_idx=i)
                for i in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 style residual scaling
        for pn, p in self.named_parameters():
            if pn.endswith("fc2.weight") or pn.endswith("o_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = input_ids.shape
        if T > self.max_seq_len:
            raise ValueError(f"seq len {T} > max_seq_len {self.max_seq_len}")
        pos = torch.arange(T, device=input_ids.device)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new: int = 64,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        ids = input_ids
        for _ in range(max_new):
            ctx = ids[:, -self.max_seq_len :]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)
            if eos_id is not None and int(next_id.item()) == eos_id:
                break
        return ids


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


# Presets
PRESETS = {
    "tiny": dict(d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=64),  # smoke
    "small": dict(d_model=256, n_layers=6, n_heads=8, d_ff=1024, max_seq_len=256),  # ~15M
    "base": dict(d_model=768, n_layers=12, n_heads=12, d_ff=3072, max_seq_len=512),  # ~100M
    # GPT-2-medium-like; ~320M with vocab 16k (tied). Needs AMP + grad checkpoint on T4 16GB.
    "medium": dict(d_model=1024, n_layers=24, n_heads=16, d_ff=4096, max_seq_len=512),
}

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def require(ok,message):
 if not ok:raise RuntimeError('FAIL CLOSED: '+message)

def atomic_json(p,obj):
 p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));os.replace(tmp,p)

def matching_input(filename,digest):
 paths=sorted(INPUT_ROOT.rglob(filename))
 matches=[p for p in paths if p.is_file() and sha(p)==digest]
 require(len(matches)>0,f'No hash-verified input {filename}; attach the correct private datasets')
 return matches[0]

def get_batch(arr,batch,rng,device):
 # Exactly the historical aligned 512-token sampling procedure.
 n=(len(arr)-1)//CTX
 ix=rng.integers(0,n,size=batch)
 chunks=np.stack([np.array(arr[int(i)*CTX:int(i)*CTX+CTX+1],dtype=np.int64) for i in ix])
 return torch.from_numpy(chunks[:,:-1].copy()).to(device),torch.from_numpy(chunks[:,1:].copy()).to(device)

def amp(device):return torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda')

@torch.no_grad()
def evaluate(model,val,tok,corpus,device):
 model.eval();rng=np.random.default_rng(123);losses=[]
 for _ in range(20):
  x,y=get_batch(val,min(4,BATCH),rng,device)
  with amp(device):_,loss=model(x,y)
  losses.append(float(loss))
 old=float(np.mean(losses));nll=0.;nt=0;nb=0
 # Identical owned-tokenizer, EOS-start-only, stride256/context512 evaluation.
 for doc in corpus:
  ids=tok.encode(doc['text']).ids
  require(tok.decode(ids)==doc['text'] and 2 not in ids,'lossy fair-corpus tokenization')
  seq=[1]+ids
  for st in range(0,len(ids),256):
   end=min(len(ids),st+256);left=max(0,end-CTX)
   x=torch.tensor([seq[left:end]],dtype=torch.long,device=device)
   y=torch.tensor([seq[left+1:end+1]],dtype=torch.long,device=device)
   if st>left:y[:,:st-left]=-100
   with amp(device):logits,_=model(x)
   nll+=float(F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum'))
   nt+=end-st
  nb+=len(doc['text'].encode('utf-8'))
 model.train();result={'old_val_ce':old,'old_val_ppl':math.exp(old),'fair_bpb':nll/math.log(2)/nb,'fair_nll_per_token':nll/nt,'fair_tokens':nt,'fair_utf8_bytes':nb}
 require(all(math.isfinite(result[k]) for k in ['old_val_ce','fair_bpb','fair_nll_per_token']),'nonfinite evaluation')
 return result
EXPECTED_ARCH={'d_model':1024,'n_layers':24,'n_heads':16,'d_ff':4096,'max_seq_len':512}
EXPECTED_RESUME='ac37e296cd69afb18dea58b9f2678f3bf9a110f598283d62bf02705fa21bf918'
EXPECTED_TOK='56eb09d8cb3f92eeac8594cebb2c9c033381728fb7d45f74f0b7e1dcede50492'
OUTPUT.mkdir(parents=True,exist_ok=True)
summary={'status':'initializing','stage':'human_sft','training_enabled':RUN_TRAINING,'start_et':datetime.now(ZoneInfo('America/New_York')).isoformat(),'versions':{'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version()},'recipe':{'hours_total_budget':HOURS,'batch':BATCH,'accum':ACCUM,'context':CTX,'peak_lr':LR,'epochs_max':EPOCHS,'weight_decay':.01,'loss':'assistant targets + EOS only, token-weighted across accumulated batch','fresh_optimizer_intentional':True,'warmup_fraction':.03,'lr_schedule':'warmup + cosine to 1% floor','physical_cuda_devices_used':1},'auto_deploy':False}

def load_sft_batch(ids,masks,index,device):
 a=np.array(ids[index],dtype=np.int64);m=np.array(masks[index],dtype=np.bool_)
 x=torch.from_numpy(a[:,:-1].copy()).to(device)
 y=torch.from_numpy(np.where(m[:,1:],a[:,1:],-100).copy()).to(device)
 require(bool((y!=-100).any()),'batch has no assistant targets')
 return x,y

@torch.no_grad()
def assistant_eval(model,ids,masks,device,maximum=256):
 model.eval();nll=0.;nt=0
 for i in range(0,min(len(ids),maximum),BATCH):
  ix=np.arange(i,min(i+BATCH,len(ids),maximum));x,y=load_sft_batch(ids,masks,ix,device)
  with amp(device):logits,_=model(x)
  nll+=float(F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum'));nt+=int((y!=-100).sum())
 model.train();return {'assistant_val_ce':nll/nt,'assistant_val_ppl':math.exp(min(20,nll/nt)),'assistant_val_loss_tokens':nt,'assistant_val_examples':min(len(ids),maximum)}

def write_samples(model,tok,prompts,device):
 model.eval()
 with (OUTPUT/'samples.txt').open('w')as f:
  f.write('Evaluation only; NEVER reuse these machine continuations as human SFT data. Samples from latest.pt, not necessarily selected best.pt.\n')
  for name,prompt in prompts:
   for temp in [.7,1.0]:
    torch.manual_seed(20261109);x=torch.tensor([tok.encode(prompt).ids],device=device)
    with torch.inference_mode(),amp(device):y=model.generate(x,max_new=48,temperature=temp,top_k=40,eos_id=1)
    f.write(f'=== {name} T={temp} seed=20261109 ===\nPROMPT:\n{prompt}\nUNVERIFIED CONTINUATION:\n{tok.decode(y[0,x.shape[1]:].tolist())}\n\n')
  # Same serialization as SFT, in addition to the unchanged historical fixed prompts.
  for q in ['hi','how are you','I had a long day','What is your name?']:
   prompt='FACTS:\n\nUSER:\n'+q+'\nJARVIS:\n';torch.manual_seed(20261109);x=torch.tensor([tok.encode(prompt).ids],device=device)
   with torch.inference_mode(),amp(device):y=model.generate(x,max_new=48,temperature=.7,top_k=40,eos_id=1)
   f.write(f'=== SFT CONTRACT T=.7 ===\n{prompt}{tok.decode(y[0,x.shape[1]:].tolist())}\n\n')

def main():
 require(not RUN_TRAINING or not LOCAL_CPU_PREFLIGHT,'CPU mode is preflight-only')
 require(LOCAL_CPU_PREFLIGHT or torch.cuda.is_available(),'CUDA unavailable; never silently train on CPU')
 device=torch.device('cpu'if LOCAL_CPU_PREFLIGHT else'cuda:0');torch.set_num_threads(4)
 if device.type=='cuda':
  require('T4'in torch.cuda.get_device_name(0),'T4 recipe requires inspection on different hardware')
  summary['cuda_devices']=[torch.cuda.get_device_name(i)for i in range(torch.cuda.device_count())]
 # Do not guess which notebook/output model to fine-tune.
 candidates=[]
 for p in INPUT_ROOT.rglob('train_summary.json'):
  try:d=json.loads(p.read_text())
  except Exception:continue
  if d.get('stage')=='cpt_cooldown' and (d.get('status')=='complete' or LOCAL_CPU_PREFLIGHT and d.get('local_fixture')):candidates.append((p,d))
 require(len(candidates)==1,'attach exactly ONE completed stage-1 cooldown notebook output')
 cptpath,cpt=candidates[0];base=cptpath.parent;bestpath=base/'best.pt'
 require(cpt.get('inputs',{}).get('checkpoint_sha256')==EXPECTED_RESUME,'stage-1 lineage is not the owned checkpoint')
 require(bestpath.is_file() and sha(bestpath)==cpt['best_checkpoint_sha256'],'stage-1 best checkpoint hash mismatch')
 tokpath=base/'tokenizer.json';require(sha(tokpath)==EXPECTED_TOK,'wrong tokenizer')
 fairpath=base/'fair_corpus.jsonl';require(sha(fairpath)=='6119550b3841e4272912f4a664a1545e5396e1eb659de38abf8d67e1cda78e10','wrong fair corpus')
 prompts=json.loads((base/'frozen_prompts.json').read_text())['prompts']
 manifests=list(INPUT_ROOT.rglob('SFT_MANIFEST.json'));require(len(manifests)==1,'attach exactly one jarvis-human-sft dataset')
 mfpath=manifests[0];mf=json.loads(mfpath.read_text());data=mfpath.parent
 require(sha(mfpath)==EXPECTED_SFT_MANIFEST,'SFT dataset revision differs from reviewed package')
 require(mf['no_external_model_used'] and mf['persona_examples_included']==0,'unexpected persona/model-generated data')
 require(mf['tokenizer_sha256']==EXPECTED_TOK,'SFT tokenizer changed')
 for f in mf['files']:require(sha(data/f['file'])==f['sha256'],'SFT input hash mismatch: '+f['file'])
 arrays={}
 for split in ['train','val','test']:
  ids=np.load(data/(split+'_ids.npy'),mmap_mode='r');m=np.load(data/(split+'_mask.npy'),mmap_mode='r')
  require(ids.dtype==np.uint16 and m.dtype==np.bool_ and ids.shape==m.shape and ids.shape==(mf['splits'][split]['examples'],513),'bad SFT array shape/dtype')
  require(int(ids.max())<16000 and not bool(m[:,0].any()) and bool((m[:,1:].sum(1)>0).all()),'bad IDs/assistant masks')
  require(bool((ids[:,0]==1).all()),'EOS/BOS boundary changed')
  arrays[split]=(ids,m)
 # Re-audit every retained target and its token mask against the human-text audit file.
 import gzip
 indexes={'train':0,'val':0,'test':0};audited=0
 with gzip.open(data/'examples.jsonl.gz','rt')as f:
  tok=Tokenizer.from_file(str(tokpath))
  for line in f:
   r=json.loads(line);require(r['human_target']is True,'nonhuman target record')
   src=r['source'];proof=r['provenance']
   require(src in ['oasst1','taskmaster1_self','dolly15k_grounded','squad2_grounded'],'unknown training source')
   if src=='oasst1':require(proof['synthetic']is False and not proof['model_name'] and proof['human_ancestor_ids'],'unverified OASST ancestry')
   if r['facts']:require(r['answer']in r['facts'],'grounding answer no longer retained verbatim in FACTS')
   split=r['split'];i=indexes[split];indexes[split]+=1;ids,m=arrays[split];target=ids[i][m[i]].tolist()
   require(target[-1]==1 and tok.decode(target[:-1])==r['answer'] and hashlib.sha256(r['answer'].encode()).hexdigest()==r['target_sha256'],'assistant labels do not match the human target')
   # User/history/facts must all be masked. Shifted y predicts the first answer at its boundary.
   prefix=[1]+tok.encode(r['prefix']).ids
   require(not bool(m[i,:len(prefix)].any()) and bool(m[i,len(prefix):len(prefix)+len(target)].all()),'prefix/assistant boundary mismatch')
   audited+=1
 require(all(indexes[k]==len(arrays[k][0])for k in indexes),'audit row counts differ')
 trainids,trainmask=arrays['train'];valids,valmask=arrays['val']
 data_hashes=cpt['inputs']['training_arrays_sha256']
 trainpath=matching_input('train_tokens.npy',data_hashes['train_tokens.npy']['sha256'])
 valpath=matching_input('val_tokens.npy',data_hashes['val_tokens.npy']['sha256'])
 val=np.load(valpath,mmap_mode='r');require(val.shape==(3999745,)and val.dtype==np.uint16,'legacy val differs')
 corpus=[json.loads(l)for l in fairpath.read_text().splitlines()]
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 if device.type=='cuda':torch.cuda.manual_seed_all(SEED)
 ck=torch.load(bestpath,map_location='cpu',weights_only=True,mmap=True)
 require(ck['meta']['arch']==EXPECTED_ARCH and ck['meta']['attn']=='plain'and ck['meta']['vocab_size']==16000,'source model architecture mismatch')
 model=JarvisTransformer(vocab_size=16000,attn='plain',gradient_checkpointing=True,**EXPECTED_ARCH).to(device);model.load_state_dict(ck['model'],strict=True)
 require(count_parameters(model)==319121408,'wrong parameter count')
 for p in model.parameters():require(torch.isfinite(p).all().item(),'nonfinite source model')
 meta=dict(ck['meta']);base_step=ck['step'];del ck;gc.collect()
 # Intentionally fresh optimizer for behavioral SFT; NOT a failed CPT resume.
 opt=torch.optim.AdamW(model.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01);scaler=torch.amp.GradScaler(device.type)
 require(len(opt.state)==0,'fresh SFT optimizer must not inherit old Adam moments accidentally')
 baseline={**evaluate(model,val,tok,corpus,device),**assistant_eval(model,valids,valmask,device,maximum=32 if LOCAL_CPU_PREFLIGHT else 256)}
 require(abs(baseline['old_val_ce']-cpt['best_val_loss'])<.03,'stage-1 best old-val score not reproduced')
 summary.update(status='preflight_passed_no_training',source_cpt_summary=str(cptpath),source_base_step=base_step,source_base_sha256=sha(bestpath),source_best_val_loss=cpt['best_val_loss'],sft_manifest_sha256=EXPECTED_SFT_MANIFEST,audited_human_targets=audited,data=mf['splits'],baseline=baseline,licenses=[x['license']for x in mf['sources']],persona_status='none; waiting for genuinely human-authored lines',grounded_fraction_train=mf['splits']['train']['grounded_examples']/len(trainids),abstention_prose='not manufactured; unanswerable samples excluded')
 atomic_json(OUTPUT/'train_summary.json',summary);print('SFT PREFLIGHT PASSED',json.dumps(baseline),flush=True)
 if not RUN_TRAINING:return
 deadline=START_WALL+HOURS*3600-600;require(deadline-time.monotonic()>900,'insufficient remaining SFT budget')
 require(shutil.disk_usage(OUTPUT).free>10_000_000_000,'need >10GB free for atomic best/latest')
 shutil.copyfile(bestpath,OUTPUT/'best.pt')
 for name in ['tokenizer.json','fair_corpus.jsonl','frozen_prompts.json']:shutil.copyfile(base/name,OUTPUT/name)
 shutil.copyfile(mfpath,OUTPUT/'SFT_MANIFEST.json')
 rng=np.random.default_rng(SEED);order=rng.permutation(len(trainids));epoch=0;cursor=0;step=0;updates=0;input_tokens=0;loss_tokens=0
 total_steps=math.ceil(len(trainids)/(BATCH*ACCUM))*EPOCHS;warmup=max(1,int(total_steps*.03));best_loss=baseline['assistant_val_ce'];best_step=0;bad=0;best_is_sft=False;metrics=baseline
 start_train=time.monotonic();last_save=start_train;stop='time_budget'
 def save_best():
  tmp=OUTPUT/'best.pt.tmp'
  require(shutil.disk_usage(OUTPUT).free>850_000_000,'insufficient atomic best space')
  try:
   sd={k:(v.detach().cpu().half()if v.is_floating_point()else v.detach().cpu())for k,v in model.state_dict().items()}
   torch.save({'model':sd,'step':step,'base_step':base_step,'stage':'human_sft','meta':dict(meta,model_only=True,fp16=True),'metrics':metrics},tmp)
   chk=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True);require(chk['step']==step,'best save verification failed');del chk
   os.replace(tmp,OUTPUT/'best.pt');atomic_json(OUTPUT/'best.json',{'sft_step':step,'base_step':base_step,'assistant_val_ce':best_loss,'metrics':metrics,'sha256':sha(OUTPUT/'best.pt')})
  finally:
   if tmp.exists():tmp.unlink()
 def save_latest():
  require(shutil.disk_usage(OUTPUT).free>4_700_000_000,'insufficient atomic latest space; stop')
  tmp=OUTPUT/'latest.pt.tmp'
  try:
   payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'base_step':base_step,'meta':meta,'stage':'human_sft','scheduler':{'kind':'warmup_cosine','total_steps':total_steps,'warmup_steps':warmup,'last_step':step,'last_lr':opt.param_groups[0]['lr']},'rng':{'torch_cpu':torch.get_rng_state(),'torch_cuda_all':torch.cuda.get_rng_state_all(),'python':random.getstate(),'sampler':rng.bit_generator.state},'sampler':{'epoch':epoch,'cursor':cursor,'order':torch.tensor(order,dtype=torch.long)},'successful_updates':updates,'input_tokens_padded':input_tokens,'assistant_loss_tokens':loss_tokens,'pending_accumulation':0,'sft_manifest_sha256':EXPECTED_SFT_MANIFEST,'resolved_args':summary['recipe'],'best':{'assistant_val_ce':best_loss,'step':best_step,'is_sft':best_is_sft},'session_summary':dict(summary,status='checkpoint')}
   torch.save(payload,tmp)
   with tmp.open('rb')as f:os.fsync(f.fileno())
   import zipfile
   with zipfile.ZipFile(tmp)as z:require(z.testzip()is None,'latest ZIP CRC failed')
   chk=torch.load(tmp,map_location='cpu',weights_only=True,mmap=True);require(chk['step']==step and chk['pending_accumulation']==0 and len(chk['optimizer']['state'])in[0,292],'latest structural check failed');del chk
   os.replace(tmp,OUTPUT/'latest.pt');(OUTPUT/'latest.txt').write_text('latest.pt\n');atomic_json(OUTPUT/'latest.json',{'sft_step':step,'sha256':sha(OUTPUT/'latest.pt'),'successful_updates':updates})
  finally:
   if tmp.exists():tmp.unlink()
 atomic_json(OUTPUT/'best.json',{'sft_step':0,'is_sft':False,'source':'unchanged stage-1 reference','assistant_val_ce':best_loss,'sha256':sha(OUTPUT/'best.pt')})
 save_latest();summary['status']='training'
 with (OUTPUT/'metrics.jsonl').open('a',buffering=1)as log:
  log.write(json.dumps({'step':0,'phase':'baseline',**baseline})+'\n')
  while epoch<EPOCHS and time.monotonic()<deadline:
   if cursor>=len(order):epoch+=1;cursor=0;order=rng.permutation(len(trainids))
   if epoch>=EPOCHS:stop='epochs_complete';break
   ix=order[cursor:min(cursor+BATCH*ACCUM,len(order))];cursor+=len(ix)
   denominator=int(trainmask[ix,1:].sum());require(denominator>0,'empty effective assistant batch')
   progress=min(1.,max((step+1)/total_steps,(time.monotonic()-start_train)/(deadline-start_train)))
   if step<warmup:lr_now=LR*(step+1)/warmup
   else:
    p=min(1.,max((step-warmup)/(max(1,total_steps-warmup)),progress));lr_now=LR*(.01+.99*.5*(1+math.cos(math.pi*p)))
   for g in opt.param_groups:g['lr']=lr_now
   opt.zero_grad(set_to_none=True);nll=0.
   for i in range(0,len(ix),BATCH):
    x,y=load_sft_batch(trainids,trainmask,ix[i:i+BATCH],device)
    with amp(device):logits,_=model(x)
    loss=F.cross_entropy(logits.float().reshape(-1,16000),y.reshape(-1),ignore_index=-100,reduction='sum')
    require(torch.isfinite(loss).item(),'nonfinite assistant loss');nll+=float(loss.detach());scaler.scale(loss/denominator).backward()
   scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
   before=int(next(iter(opt.state.values()))['step'].item())if opt.state else 0
   scaler.step(opt);scaler.update();after=int(next(iter(opt.state.values()))['step'].item())if opt.state else 0
   updates+=after-before;step+=1;input_tokens+=len(ix)*512;loss_tokens+=denominator;opt.zero_grad(set_to_none=True)
   if step%25==0:
    row={'step':step,'epoch':epoch,'phase':'train','assistant_ce':nll/denominator,'lr':lr_now,'input_tokens_padded':input_tokens,'assistant_loss_tokens':loss_tokens,'tokens_per_sec':input_tokens/(time.monotonic()-start_train),'successful_updates':updates};log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
   if step%200==0 or cursor>=len(order):
    metrics={**evaluate(model,val,tok,corpus,device),**assistant_eval(model,valids,valmask,device)};log.write(json.dumps({'step':step,'phase':'eval',**metrics})+'\n')
    preserve=metrics['old_val_ce']<=baseline['old_val_ce']+.25 and metrics['fair_bpb']<=baseline['fair_bpb']*1.05
    if metrics['assistant_val_ce']<best_loss-1e-4 and preserve:best_loss=metrics['assistant_val_ce'];best_step=step;bad=0;best_is_sft=True;save_best()
    else:bad+=1
    if not preserve and (metrics['old_val_ce']>baseline['old_val_ce']+.5 or metrics['fair_bpb']>baseline['fair_bpb']*1.15):stop='base_preservation_gate';break
    if bad>=4:stop='early_stop_4_evaluations';break
   if time.monotonic()-last_save>=900:
    summary.update(end_step=step,best_step=best_step,best_assistant_val_ce=best_loss,latest_metrics=metrics,input_tokens_padded=input_tokens,assistant_loss_tokens=loss_tokens)
    save_latest();last_save=time.monotonic();atomic_json(OUTPUT/'train_summary.json',summary)
  metrics={**evaluate(model,val,tok,corpus,device),**assistant_eval(model,valids,valmask,device)}
  preserve=metrics['old_val_ce']<=baseline['old_val_ce']+.25 and metrics['fair_bpb']<=baseline['fair_bpb']*1.05
  if metrics['assistant_val_ce']<best_loss-1e-4 and preserve:best_loss=metrics['assistant_val_ce'];best_step=step;best_is_sft=True;save_best()
  test_metrics=assistant_eval(model,*arrays['test'],device,maximum=512)
  test_metrics={k.replace('assistant_val','assistant_test'):v for k,v in test_metrics.items()}
  summary.update(status='complete',stop_reason=stop,end_step=step,epochs_fully_completed=epoch,epoch_cursor=cursor,input_tokens_padded=input_tokens,assistant_loss_tokens=loss_tokens,successful_updates=updates,best_step=best_step,best_assistant_val_ce=best_loss,best_is_sft=best_is_sft,best_checkpoint_sha256=sha(OUTPUT/'best.pt'),last_metrics=metrics,held_out_assistant_test=test_metrics,latest_passes_base_preservation=preserve,samples_checkpoint='latest.pt',training_seconds=time.monotonic()-start_train,promotion='NOT authorized automatically; human review + live regression gates required')
  save_latest();write_samples(model,tok,prompts,device);log.write(json.dumps({'step':step,'phase':'final',**metrics,**test_metrics})+'\n')
try:
 main()
except BaseException as exc:
 summary.update(status='failed_closed',error=type(exc).__name__+': '+str(exc));traceback.print_exc();raise
finally:
 summary['end_et']=datetime.now(ZoneInfo('America/New_York')).isoformat();summary['total_wall_seconds']=time.monotonic()-START_WALL
 atomic_json(OUTPUT/'train_summary.json',summary);print('SUMMARY',json.dumps(summary,default=str),flush=True)
