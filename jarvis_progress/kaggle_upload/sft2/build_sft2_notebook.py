"""Assemble the round-2 Kaggle notebook from the round-1 LAUNCH notebook's unchanged model/helper cells + new config/body."""
import json,hashlib,sys
from pathlib import Path
H=Path(__file__).parent;src=json.load(open(H.parent/'launch/jarvis_medium_human_sft_LAUNCH.ipynb'))
man=hashlib.sha256((H/'jarvis-human-sft2/SFT2_MANIFEST.json').read_bytes()).hexdigest()
cfg=(H/'sft2_config.py').read_text().replace('__FILLED_BY_BUILD__',man)
local=len(sys.argv)>1 and sys.argv[1]=='local'
if local:
 cfg=cfg.replace('RUN_TRAINING = True','RUN_TRAINING = False').replace('LOCAL_CPU_PREFLIGHT = False','LOCAL_CPU_PREFLIGHT = True').replace('INPUT_ROOT = Path("/kaggle/input")','INPUT_ROOT = Path("/workspace/jarvis/kaggle_upload/sft2/local_fixture/input")').replace('OUTPUT = Path("/kaggle/working/jarvis_human_sft2_output")','OUTPUT = Path("/workspace/jarvis/kaggle_upload/sft2/local_fixture/output")')
md="""# Round 2 — own 319M human SFT from SFT-800 (speaker perspective, small talk, grounded rephrase)

Starts ONLY from the owned SFT-800 weights (sha 7b053921…). Data: hash-pinned `lanneryen/jarvis-human-sft2` (human-written only: OASST2 Apache-2.0, Topical-Chat CDLA-Sharing-1.0, Wizard of Wikipedia CC-BY-4.0, EmpatheticDialogues CC-BY-4.0 via ParlAI) plus a fixed replay subset of round-1 `lanneryen/jarvis-human-sft`. No pretrained weights, external LLM/API, teacher, classifier, embeddings or synthetic targets. Prompt/history/FACTS/pad tokens are masked.

Inputs: (1) the completed round-1 notebook OUTPUT `lanneryen/jarvis-medium-human-sft` (best.pt = SFT-800), (2) `lanneryen/jarvis-human-sft2`, (3) `lanneryen/jarvis-human-sft`, (4) `lanneryen/jarvis-data-medium` (legacy validation only). GPU T4 x2 (one CUDA device used), Internet OFF. Preflight always runs first and fails closed. Base-preservation gate is absolute vs the CPT cooldown baseline. No automatic promotion."""
cells=[{'cell_type':'markdown','metadata':{},'source':md},src['cells'][1],{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':cfg},src['cells'][3],src['cells'][4],{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'sft2_body.py').read_text()}]
for c in cells:
 if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None
nb={'cells':cells,'metadata':src['metadata'],'nbformat':src['nbformat'],'nbformat_minor':src['nbformat_minor']}
out=H/('local_fixture/preflight.ipynb' if local else 'jarvis_medium_human_sft2_LAUNCH.ipynb');out.parent.mkdir(exist_ok=True)
json.dump(nb,open(out,'w'),indent=1);print(out,man)
if local:(H/'local_fixture/preflight.py').write_text('\n\n'.join(''.join(c['source']) if isinstance(c['source'],list) else c['source'] for c in cells if c['cell_type']=='code'))
