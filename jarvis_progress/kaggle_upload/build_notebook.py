from pathlib import Path
import json,hashlib
O=Path(__file__).parent;P=O/'jarvis-medium-resume'
# Only the plain-attention class is embedded; no FBSC/quantum implementation is shipped.
a=Path('/workspace/jarvis_kaggle/model/attention.py').read_text().split('class QuantumMultiHeadAttention')[0]
a=a.replace('from __future__ import annotations','')
t=Path('/workspace/jarvis_kaggle/model/transformer.py').read_text().replace('from __future__ import annotations','').replace('from .attention import PlainMultiHeadAttention, QuantumMultiHeadAttention','')
t=t.replace('self.attn = QuantumMultiHeadAttention(d_model, n_heads, dropout=dropout, seed=1000 + layer_idx)','raise ValueError("Only owned plain attention is supported in this continuation")')
t=t.replace('assert attn in ("plain", "quantum")','assert attn == "plain"')
model=a+'\n'+t
trainer=(O/'continuation_body.py').read_text()
config='''# Deliberate launch interlock. Preparation/preflight is the default; no training starts accidentally.
RUN_TRAINING = False  # Change to True only for the separately approved Kaggle run.
LOCAL_CPU_PREFLIGHT = False  # Local structural test only; cannot enable training on CPU.
INPUT_ROOT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/jarvis_medium_output")
HOURS = 3.75  # CPT stage total budget; reserves 10 minutes for finalization.
CPT_EXTRA_STEPS = 3000  # about 49.15M token presentations maximum
CPT_DECAY_START = .80
LR_FLOOR = .01  # finish near 1.5e-6, not another full warmup
BATCH = 2
ACCUM = 16
CTX = 512
LR = 1.5e-4  # preserve loaded AdamW state; deliberate final cooldown schedule follows.
EVAL_EVERY = 500
CHECKPOINT_SECONDS = 900
PATIENCE = 6
SEED = 42
'''
imports='''import os,sys,json,math,time,random,hashlib,shutil,gc,traceback,platform
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
os.environ['TOKENIZERS_PARALLELISM']='false'
START_WALL=time.monotonic()
'''
nb={'cells':[], 'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'},'kaggle':{'accelerator':'gpu','isInternetEnabled':False,'language':'python','sourceType':'notebook'}},'nbformat':4,'nbformat_minor':5}
def cell(kind,source):
 c={'cell_type':kind,'id':hashlib.sha256(source.encode()).hexdigest()[:12],'metadata':{},'source':source.splitlines(keepends=True)}
 if kind=='code':c.update(execution_count=None,outputs=[])
 nb['cells'].append(c)
cell('markdown', '# Stage 1/2 — JARVIS owned 319M: continuation + cooldown\n\nNo pretrained weights, external LLM, distillation, QPU, or FBSC code. Inputs: private `lanneryen/jarvis-medium-resume` plus existing `lanneryen/jarvis-data-medium`. 3.75h TOTAL stage cap (3–4h); stable then final 20% cosine cooldown to 1% LR. GPU T4 ×2 environment; this reference trainer uses **one GPU**. Internet OFF. Read the adjacent UI_INSTRUCTIONS.md.\n\nDefault is **preflight only**. Set RUN_TRAINING=True only for an approved launch. All source is embedded here; do not attach the stale code ZIP. Old resume lacks RNG/sampler state: optimizer-preserving but not bit-exact. Then run jarvis_medium_human_sft.ipynb (separate ≤3.75h stage) with the saved output attached. The 32-conversation corpus is evaluation-only, not training data.\n')
cell('code',imports);cell('code',config);cell('code',model);cell('code',trainer)
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'<notebook>','exec')
(O/'jarvis_medium_continue.ipynb').write_text(json.dumps(nb,indent=1))
print('Notebook bytes',(O/'jarvis_medium_continue.ipynb').stat().st_size)
