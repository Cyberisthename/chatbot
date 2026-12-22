"""Assemble the DISTILL-4 Kaggle notebook: unchanged SFT1 import/model/helper cells + LoRA wrap + DISTILL-4 config/body. Refuses if prereg, locked code or eval hashes drifted."""
import json,hashlib,sys
from pathlib import Path
H=Path(__file__).parent
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
prereg=h(H/'PREREG.md')
if prereg!=(H/'PREREG.sha256').read_text().split()[0]:raise SystemExit('PREREG.md drifted; refuse to build')
LOCKED={'distill4_body.py':'5121c5ba5871458387436ccaa058ad728c9732140d93bbb677838453d10ec538','distill4_config.py':'45f5e6d88f1c2910492c06a18177dea71b4aa98b731c68053a1ee56a21dcf1df','lora_wrap.py':'dc524e850eaf7dbd179555df21c726a89f524031dec460a97db6c899baebfa58'}
preg_txt=(H/'PREREG.md').read_text()
for f,want in LOCKED.items():
    if want.startswith('__'):raise SystemExit('builder hashes not filled after prereg freeze')
    if h(H/f)!=want:raise SystemExit(f'{f} drifted from the prereg hash')
    if want not in preg_txt:raise SystemExit('prereg does not pin '+f)
VI=Path('/workspace/jarvis/jarvis11_distill/eval/voice_items.json');vtxt=VI.read_text()
VSHA='9e3d51d83e0a0b41b0337f666c1d077f2fd396d34b461aa5ef5404754b2677f9'
if hashlib.sha256(vtxt.encode()).hexdigest()!=VSHA or "'''" in vtxt:raise SystemExit('voice items drifted')
src=json.load(open(H.parent/'launch/jarvis_medium_human_sft_LAUNCH.ipynb'))
cfg=(H/'distill4_config.py').read_text().replace('__PREREG_SHA_FILLED_BY_BUILD__',prereg).replace('__VOICE_ITEMS_FILLED_BY_BUILD__',vtxt)
local=len(sys.argv)>1 and sys.argv[1]=='local'
if local:
    fx=H/'local_fixture'
    cfg=(cfg.replace('RUN_TRAINING = True','RUN_TRAINING = False').replace('LOCAL_CPU_PREFLIGHT = False','LOCAL_CPU_PREFLIGHT = True')
         .replace('INPUT_ROOT = Path("/kaggle/input")',f'INPUT_ROOT = Path("{fx}/input")')
         .replace('OUTPUT = Path("/kaggle/working/jarvis_distill4_output")',f'OUTPUT = Path("{fx}/output")'))
md="""# DISTILL-4: D12 12-layer JARVIS voice, distilled from SFT3 (owned lineage)

Student D12 is a depth-pruned copy of the frozen SFT3 teacher (SFT-800 7b053921… + SFT3 LoRA 788cf98c…, unmerged), keeping teacher layers [0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23] (168,015,872 params). Training recipe matches DISTILL-2: 50% round-1 replay per step, round-1 loss weights CE 0.5 / KL-assist 2.0 / KL-prompt 1.0, selection 0.3*r2_val + 0.7*r1_val on ALL val rows, wall-clock cosine (peak 2e-4, fresh init), train cap 2 h 45 min. Data: hash-pinned `lanneryen/jarvis-human-sft2` + `lanneryen/jarvis-human-sft` only (human-written, openly licensed). No pretrained weights, HF/PEFT, external API, synthetic targets or precomputed logits.

Prereg sha256 `"""+prereg+"""` (frozen before this notebook was built). Eligibility E1-E4 unchanged; promotion needs local staging gates + Lanner review.

Inputs: (1) notebook OUTPUT `lanneryen/jarvis-medium-human-sft3` (v1), (2) `lanneryen/jarvis-human-sft2`, (3) `lanneryen/jarvis-human-sft`, (4) `lanneryen/jarvis-data-medium` (legacy val, reporting only). GPU T4 x2, Internet OFF, Save & Run All. Hard wall 3.75 h."""
cells=[{'cell_type':'markdown','metadata':{},'source':md},src['cells'][1],{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':cfg},src['cells'][3],src['cells'][4],
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'lora_wrap.py').read_text()},
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'distill4_body.py').read_text()}]
for c in cells:
    if c['cell_type']=='code':
        c['outputs']=[];c['execution_count']=None
        if isinstance(c.get('source'),list):c['source']=''.join(c['source'])
nb={'cells':cells,'metadata':src['metadata'],'nbformat':src['nbformat'],'nbformat_minor':src['nbformat_minor']}
out=H/('local_fixture/preflight.ipynb' if local else 'jarvis_distill4_LAUNCH.ipynb');out.parent.mkdir(exist_ok=True)
json.dump(nb,open(out,'w'),indent=1);print(out,prereg,out.stat().st_size)
