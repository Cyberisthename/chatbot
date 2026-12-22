"""Assemble the DISTILL-1 Kaggle notebook: unchanged SFT1 import/model/helper cells + LoRA wrap + DISTILL config/body. Refuses if prereg or eval hashes drifted."""
import json,hashlib,sys
from pathlib import Path
H=Path(__file__).parent
prereg=hashlib.sha256((H/'PREREG.md').read_bytes()).hexdigest();want=(H/'PREREG.sha256').read_text().split()[0]
if prereg!=want:raise SystemExit(f'PREREG.md hash {prereg} != frozen {want}; refuse to build')
VI=Path('/workspace/jarvis/jarvis11_distill/eval/voice_items.json');vtxt=VI.read_text()
VSHA='9e3d51d83e0a0b41b0337f666c1d077f2fd396d34b461aa5ef5404754b2677f9'
if hashlib.sha256(vtxt.encode()).hexdigest()!=VSHA or "'''" in vtxt:raise SystemExit('voice items drifted')
am=hashlib.sha256((H/'AMENDMENT_01.md').read_bytes()).hexdigest()
if am!=(H/'AMENDMENT_01.sha256').read_text().split()[0]:raise SystemExit('amendment drifted')
src=json.load(open(H.parent/'launch/jarvis_medium_human_sft_LAUNCH.ipynb'))
cfg=(H/'distill_config.py').read_text().replace('__PREREG_SHA_FILLED_BY_BUILD__',prereg).replace('__VOICE_ITEMS_FILLED_BY_BUILD__',vtxt).replace('__AMENDMENT_01_SHA_FILLED_BY_BUILD__',am)
local=len(sys.argv)>1 and sys.argv[1]=='local'
if local:
    cfg=(cfg.replace('RUN_TRAINING = True','RUN_TRAINING = False').replace('LOCAL_CPU_PREFLIGHT = False','LOCAL_CPU_PREFLIGHT = True')
         .replace('INPUT_ROOT = Path("/kaggle/input")','INPUT_ROOT = Path("/workspace/jarvis/kaggle_upload/distill1/local_fixture/input")')
         .replace('OUTPUT = Path("/kaggle/working/jarvis_distill1_output")','OUTPUT = Path("/workspace/jarvis/kaggle_upload/distill1/local_fixture/output")'))
md="""# DISTILL-1: small fast JARVIS voice distilled from SFT3 (owned lineage)

Teacher = frozen SFT-800 (sha 7b053921…) + SFT3 LoRA adapter (sha 788cf98c…, unmerged). Students D8 (8 of 24 layers, 117.6M) and D4 (4 layers, 67.3M) are depth-pruned copies of our own teacher, then distilled with KL to the teacher logits (assistant + prompt tokens) + CE on human-written targets + full round-1 replay. Data: hash-pinned `lanneryen/jarvis-human-sft2` + `lanneryen/jarvis-human-sft` only. No pretrained weights, HF/PEFT downloads, external LLM/API, synthetic targets or precomputed logits.

Prereg sha256 `"""+prereg+"""` (frozen before this notebook was built); Amendment 01 sha `"""+am+"""` (selection = mean of r2/r1 val CE; written before any Kaggle run). Fresh voice eval (80 items incl. 25 multi-step reasoning + 15 conversation) embedded and hash-checked (sha 9e3d51d8…). Eligibility E1-E4 only; promotion needs local staging gates + Lanner review.

Inputs: (1) notebook OUTPUT `lanneryen/jarvis-medium-human-sft3` (v1), (2) `lanneryen/jarvis-human-sft2`, (3) `lanneryen/jarvis-human-sft`, (4) `lanneryen/jarvis-data-medium` (legacy val, reporting only). GPU T4 x2, Internet OFF, Save & Run All. Hard wall 3.0 h."""
cells=[{'cell_type':'markdown','metadata':{},'source':md},src['cells'][1],{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':cfg},src['cells'][3],src['cells'][4],
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'lora_wrap.py').read_text()},
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'distill_body.py').read_text()}]
for c in cells:
    if c['cell_type']=='code':
        c['outputs']=[];c['execution_count']=None
        if isinstance(c.get('source'),list):c['source']=''.join(c['source'])
nb={'cells':cells,'metadata':src['metadata'],'nbformat':src['nbformat'],'nbformat_minor':src['nbformat_minor']}
out=H/('local_fixture/preflight.ipynb' if local else 'jarvis_distill1_LAUNCH.ipynb');out.parent.mkdir(exist_ok=True)
json.dump(nb,open(out,'w'),indent=1);print(out,prereg,out.stat().st_size)
if local:(H/'local_fixture/preflight.py').write_text('\n\n'.join(c['source'] for c in cells if c['cell_type']=='code'))
