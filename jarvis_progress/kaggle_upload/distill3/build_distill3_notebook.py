"""Assemble the DISTILL-3 Kaggle notebook: unchanged SFT1 import/model/helper cells + LoRA wrap + DISTILL-3 config/body. Refuses if prereg, locked code or eval hashes drifted."""
import json,hashlib,sys
from pathlib import Path
H=Path(__file__).parent
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
prereg=h(H/'PREREG.md')
if prereg!=(H/'PREREG.sha256').read_text().split()[0]:raise SystemExit('PREREG.md drifted; refuse to build')
LOCKED={'distill3_body.py':'cac565124cfad619f927755bb114e8e37f115df599ba733101ba3742e31e7225','distill3_config.py':'cf595b9e88fea24ddf7a5df812ceaf8a199ead714035dbd850cbc7c117f685d3','lora_wrap.py':'dc524e850eaf7dbd179555df21c726a89f524031dec460a97db6c899baebfa58'}
preg_txt=(H/'PREREG.md').read_text()
for f,want in LOCKED.items():
    if h(H/f)!=want:raise SystemExit(f'{f} drifted from the prereg hash')
    if want not in preg_txt:raise SystemExit('prereg does not pin '+f)
am_path=H/'AMENDMENT_01.md'
am=''
if am_path.exists():
    am=h(am_path)
    if am!=(H/'AMENDMENT_01.sha256').read_text().split()[0]:raise SystemExit('amendment drifted')
    if am not in preg_txt+(H/'AMENDMENT_01.md').read_text():raise SystemExit('prereg/amendment does not pin amendment sha')
VI=Path('/workspace/jarvis/jarvis11_distill/eval/voice_items.json');vtxt=VI.read_text()
VSHA='9e3d51d83e0a0b41b0337f666c1d077f2fd396d34b461aa5ef5404754b2677f9'
if hashlib.sha256(vtxt.encode()).hexdigest()!=VSHA or "'''" in vtxt:raise SystemExit('voice items drifted')
src=json.load(open(H.parent/'launch/jarvis_medium_human_sft_LAUNCH.ipynb'))
cfg=(H/'distill3_config.py').read_text().replace('__PREREG_SHA_FILLED_BY_BUILD__',prereg)
if am:
    cfg=cfg.replace("PREREG_SHA = '"+prereg+"'","PREREG_SHA = '"+prereg+"'\nAMENDMENT_01_SHA = '"+am+"'")
cfg=cfg.replace('__VOICE_ITEMS_FILLED_BY_BUILD__',vtxt)
local=len(sys.argv)>1 and sys.argv[1]=='local'
if local:
    fx=H/'local_fixture';init_sha=(fx/'FIXTURE_INIT.sha256').read_text().split()[0]
    cfg=(cfg.replace('RUN_TRAINING = True','RUN_TRAINING = False').replace('LOCAL_CPU_PREFLIGHT = False','LOCAL_CPU_PREFLIGHT = True')
         .replace('INPUT_ROOT = Path("/kaggle/input")',f'INPUT_ROOT = Path("{fx}/input")')
         .replace('OUTPUT = Path("/kaggle/working/jarvis_distill3_output")',f'OUTPUT = Path("{fx}/output")')
         .replace("D8_INIT_SHA = 'f6f26a06ac791e0eb9d60ac975add23640c83d3c097fc0363f7b02c4d364a332'",f"D8_INIT_SHA = '{init_sha}'  # LOCAL SMOKE FIXTURE ONLY"))
md="""# DISTILL-3: D8 small JARVIS voice, frozen-lower-half continuation (owned lineage)

Init = DISTILL-2 D8 best checkpoint (student_D8_best.pt sha f6f26a06…a332, step 7500). Teacher = frozen SFT-800 (7b053921…) + SFT3 LoRA (788cf98c…, unmerged). Change vs DISTILL-2: freeze tok_emb (tied lm_head) + pos_emb + student blocks 0-3 (teacher layers 0,3,6,9); train only blocks 4-7 + ln_f (50,370,560 params). No LoRA on the frozen half. Same 50/50 round-1/round-2 replay, same round-1-heavy KL (CE 0.5 / KL-assist 2.0 / KL-prompt 1.0), selection 0.3*r2_val + 0.7*r1_val on ALL val rows, wall-clock cosine (peak 5e-5), train cap 2 h 45 min. Data: hash-pinned `lanneryen/jarvis-human-sft2` + `lanneryen/jarvis-human-sft` only (human-written, openly licensed). No pretrained weights, HF/PEFT, external API, synthetic targets or precomputed logits.

Prereg sha256 `"""+prereg+"""` (frozen before this notebook was built). Eligibility E1-E4 unchanged; promotion needs local staging gates + Lanner review.

Inputs: (1) notebook OUTPUT `lanneryen/jarvis-medium-human-sft3` (v1), (2) notebook OUTPUT `lanneryen/jarvis-distill2` (v1; the init), (3) `lanneryen/jarvis-human-sft2`, (4) `lanneryen/jarvis-human-sft`, (5) `lanneryen/jarvis-data-medium` (legacy val, reporting only). GPU T4 x2, Internet OFF, Save & Run All. Hard wall 3.75 h."""
if am:
    md=md.replace('(frozen before this notebook was built).','(frozen before this notebook was built); Amendment 01 sha `'+am+'`.')
cells=[{'cell_type':'markdown','metadata':{},'source':md},src['cells'][1],{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':cfg},src['cells'][3],src['cells'][4],
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'lora_wrap.py').read_text()},
       {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':(H/'distill3_body.py').read_text()}]
for c in cells:
    if c['cell_type']=='code':
        c['outputs']=[];c['execution_count']=None
        if isinstance(c.get('source'),list):c['source']=''.join(c['source'])
nb={'cells':cells,'metadata':src['metadata'],'nbformat':src['nbformat'],'nbformat_minor':src['nbformat_minor']}
out=H/('local_fixture/preflight.ipynb' if local else 'jarvis_distill3_LAUNCH.ipynb');out.parent.mkdir(exist_ok=True)
json.dump(nb,open(out,'w'),indent=1);print(out,prereg,out.stat().st_size)
