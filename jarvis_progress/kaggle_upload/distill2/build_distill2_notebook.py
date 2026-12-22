"""Assemble the DISTILL-2 Kaggle notebook: unchanged SFT1 import/model/helper cells + LoRA wrap + DISTILL-2 config/body. Refuses if prereg, locked code or eval hashes drifted."""
import json,hashlib,sys
from pathlib import Path
H=Path(__file__).parent
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
prereg=h(H/'PREREG.md')
if prereg!=(H/'PREREG.sha256').read_text().split()[0]:raise SystemExit('PREREG.md drifted; refuse to build')
LOCKED={'distill2_body.py':'6906e3a01d9f022c1be23d28ca408fef3b436c6e18a61d9c6ae05406dddacd4c','distill2_config.py':'7ca6ee0f83f8e8e207e099fb7e6864225bb53ee9b763a8dc857d027101d20eec','lora_wrap.py':'dc524e850eaf7dbd179555df21c726a89f524031dec460a97db6c899baebfa58'}
for f,want in LOCKED.items():
    if h(H/f)!=want:raise SystemExit(f'{f} drifted from the prereg hash')
am=h(H/'AMENDMENT_01.md')
if am!=(H/'AMENDMENT_01.sha256').read_text().split()[0]:raise SystemExit('amendment drifted')
for f,want in LOCKED.items():
    if want not in (H/'PREREG.md').read_text()+(H/'AMENDMENT_01.md').read_text():raise SystemExit('prereg/amendment does not pin '+f)
VI=Path('/workspace/jarvis/jarvis11_distill/eval/voice_items.json');vtxt=VI.read_text()
VSHA='9e3d51d83e0a0b41b0337f666c1d077f2fd396d34b461aa5ef5404754b2677f9'
if hashlib.sha256(vtxt.encode()).hexdigest()!=VSHA or "'''" in vtxt:raise SystemExit('voice items drifted')
src=json.load(open(H.parent/'launch/jarvis_medium_human_sft_LAUNCH.ipynb'))
cfg=(H/'distill2_config.py').read_text().replace('__PREREG_SHA_FILLED_BY_BUILD__',prereg).replace("PREREG_SHA = '"+prereg+"'","PREREG_SHA = '"+prereg+"'\nAMENDMENT_01_SHA = '"+am+"'").replace('__VOICE_ITEMS_FILLED_BY_BUILD__',vtxt)
local=len(sys.argv)>1 and sys.argv[1]=='local'
if local:
    fx=H/'local_fixture';init_sha=(fx/'FIXTURE_INIT.sha256').read_text().split()[0]
    cfg=(cfg.replace('RUN_TRAINING = True','RUN_TRAINING = False').replace('LOCAL_CPU_PREFLIGHT = False','LOCAL_CPU_PREFLIGHT = True')
         .replace('INPUT_ROOT = Path("/kaggle/input")',f'INPUT_ROOT = Path("{fx}/input")')
         .replace('OUTPUT = Path("/kaggle/working/jarvis_distill2_output")',f'OUTPUT = Path("{fx}/output")')
         .replace("D8_INIT_SHA = '0664f73986fbf8b6e6187740198de4ef5aee9feda75076be9f85381fda130ff7'",f"D8_INIT_SHA = '{init_sha}'  # LOCAL SMOKE FIXTURE ONLY"))
md="""# DISTILL-2: D8 small JARVIS voice, anti-forgetting continuation (owned lineage)

Init = DISTILL-1 D8 best checkpoint (student_D8_best.pt sha 0664f739…0ff7, step 3500). Teacher = frozen SFT-800 (7b053921…) + SFT3 LoRA (788cf98c…, unmerged). Changes vs DISTILL-1: wall-clock cosine that fully decays (peak 1e-4), 50% round-1 replay per step, round-1 loss weights CE 0.5 / KL-assist 2.0 / KL-prompt 1.0, selection 0.3*r2_val + 0.7*r1_val on ALL val rows, train cap 2 h 45 min. Data: hash-pinned `lanneryen/jarvis-human-sft2` + `lanneryen/jarvis-human-sft` only (human-written, openly licensed). No pretrained weights, HF/PEFT, external API, synthetic targets or precomputed logits.

Prereg sha256 `"""+prereg+"""` (frozen before this notebook was built); Amendment 01 sha `"""+am+"""` (code-only indentation fix, before any Kaggle run). Eligibility E1-E4 unchanged; promotion needs local staging gates + Lanner review.

Inputs: (1) notebook OUTPUT `lanneryen/jarvis-medium-human-sft3` (v1), (2) notebook OUTPUT `lanneryen/jarvis-distill1` (v1), (3) `lanneryen/jarvis-human-sft2`, (4) `lanneryen/jarvis-human-sft`, (5) `lanneryen/jarvis-data-medium` (legacy val, reporting only). GPU T4 x2, Internet OFF, Save & Run All. Hard wall 3.75 h."""
cells=[{'cell_type':'markdown','metadata':{},'source':md},src['cells'][1],{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':cfg},src['cells'][3],src['cells'][4],
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'lora_wrap.py').read_text()},
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'distill2_body.py').read_text()}]
for c in cells:
    if c['cell_type']=='code':
        c['outputs']=[];c['execution_count']=None
        if isinstance(c.get('source'),list):c['source']=''.join(c['source'])
nb={'cells':cells,'metadata':src['metadata'],'nbformat':src['nbformat'],'nbformat_minor':src['nbformat_minor']}
out=H/('local_fixture/preflight.ipynb' if local else 'jarvis_distill2_LAUNCH.ipynb');out.parent.mkdir(exist_ok=True)
json.dump(nb,open(out,'w'),indent=1);print(out,prereg,out.stat().st_size)
