"""Assemble the SFT3 Kaggle notebook from the unchanged SFT1/SFT2 model+helper cells + LoRA wrap + SFT3 config/body."""
import json,hashlib,sys
from pathlib import Path
H=Path(__file__).parent
prereg=hashlib.sha256((H/'PREREG.md').read_bytes()).hexdigest()
want=(H/'PREREG.sha256').read_text().split()[0]
if prereg!=want:
    raise SystemExit(f'PREREG.md hash {prereg} != frozen {want}; refuse to build')
src=json.load(open(H.parent/'launch/jarvis_medium_human_sft_LAUNCH.ipynb'))
cfg=(H/'sft3_config.py').read_text().replace('__PREREG_SHA_FILLED_BY_BUILD__',prereg)
local=len(sys.argv)>1 and sys.argv[1]=='local'
if local:
    cfg=(cfg.replace('RUN_TRAINING = True','RUN_TRAINING = False')
           .replace('LOCAL_CPU_PREFLIGHT = False','LOCAL_CPU_PREFLIGHT = True')
           .replace('INPUT_ROOT = Path("/kaggle/input")','INPUT_ROOT = Path("/workspace/jarvis/kaggle_upload/sft2/local_fixture/input")')
           .replace('OUTPUT = Path("/kaggle/working/jarvis_human_sft3_output")','OUTPUT = Path("/workspace/jarvis/kaggle_upload/sft3/local_fixture/output")'))
md="""# Round 3 — LoRA SFT on frozen SFT-800 (owned 319M)

Starts ONLY from the owned SFT-800 weights (sha 7b053921…). Base weights stay frozen. A custom LoRA wrap (r=16, alpha=32, dropout 0.05) is trained on q/k/v/o_proj + fc1/fc2, with KL/logit-distill (weight 0.5, T=1) to a frozen SFT-800 teacher. Data: hash-pinned `lanneryen/jarvis-human-sft2` (human-written only: OASST2 Apache-2.0, Topical-Chat CDLA-Sharing-1.0, Wizard of Wikipedia CC-BY-4.0, EmpatheticDialogues CC-BY-4.0 via ParlAI) plus the exact SFT2 replay subset of `lanneryen/jarvis-human-sft`. No pretrained weights, PEFT/HF downloads, external LLM/API, or synthetic targets. LoRA is saved separately and is never merged.

Prereg (frozen before this package was built): sha256 `"""+prereg+"""`. Caps: r1_val_ce ≤ 2.4922, old_val_ce / fair_bpb as SFT2, grounded unsupported not worse than the SFT-800 preflight probe. Pass only if it also beats SFT-800 on r2 val and r2 test CE.

Inputs: (1) completed round-1 notebook OUTPUT `lanneryen/jarvis-medium-human-sft` (best.pt = SFT-800), (2) `lanneryen/jarvis-human-sft2`, (3) `lanneryen/jarvis-human-sft`, (4) `lanneryen/jarvis-data-medium` (legacy validation only). GPU T4 x2, Internet OFF, Save & Run All. Hard wall 1.5 h with a 12-minute final-test reserve (target < 90 min). No automatic promotion."""
lora=(H/'lora_wrap.py').read_text()
cells=[
    {'cell_type':'markdown','metadata':{},'source':md},
    src['cells'][1],
    {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':cfg},
    src['cells'][3],
    src['cells'][4],
    {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':lora},
    {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'sft3_body.py').read_text()},
]
for c in cells:
    if c['cell_type']=='code':
        c['outputs']=[];c['execution_count']=None
        if isinstance(c.get('source'),list):
            c['source']=''.join(c['source'])
nb={'cells':cells,'metadata':src['metadata'],'nbformat':src['nbformat'],'nbformat_minor':src['nbformat_minor']}
out=H/('local_fixture/preflight.ipynb' if local else 'jarvis_medium_human_sft3_LAUNCH.ipynb')
out.parent.mkdir(exist_ok=True)
json.dump(nb,open(out,'w'),indent=1)
print(out, prereg, out.stat().st_size)
if local:
    (H/'local_fixture/preflight.py').write_text('\n\n'.join(c['source'] if isinstance(c['source'],str) else ''.join(c['source']) for c in cells if c['cell_type']=='code'))
