from pathlib import Path
import json,ast,hashlib
O=Path(__file__).parent;P=O/'jarvis-human-sft';m=json.loads((P/'SFT_MANIFEST.json').read_text())
m['curation_script_sha256']=hashlib.sha256((O/'prepare_human_sft.py').read_bytes()).hexdigest();m['files']=[]
for name in ['examples.jsonl.gz','train_ids.npy','train_mask.npy','val_ids.npy','val_mask.npy','test_ids.npy','test_mask.npy','OASST1_README.md','DOLLY15K_README.md','APACHE_2_0.txt','TASKMASTER_LICENSE_README.md','LICENSES.md','README.md','PERSONA_HUMAN_INSTRUCTIONS.md']:
 p=P/name
 with p.open('rb')as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 m['files'].append({'file':name,'bytes':p.stat().st_size,'sha256':sha})
(P/'SFT_MANIFEST.json').write_text(json.dumps(m,indent=2))
digest=hashlib.sha256((P/'SFT_MANIFEST.json').read_bytes()).hexdigest()
cpt=json.loads((O/'jarvis_medium_continue.ipynb').read_text());imports=''.join(cpt['cells'][1]['source']);model=''.join(cpt['cells'][3]['source'])
src=(O/'continuation_body.py').read_text();tree=ast.parse(src);names=['sha','require','atomic_json','matching_input','get_batch','amp','evaluate'];helpers='\n\n'.join((('@torch.no_grad()\n'if n.name=='evaluate'else'')+ast.get_source_segment(src,n))for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))and n.name in names)
config=f'''RUN_TRAINING = False  # True only for separately approved Stage-2 launch.
LOCAL_CPU_PREFLIGHT = False  # Cannot enable training on CPU.
INPUT_ROOT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/jarvis_human_sft_output")
HOURS = 3.75  # TOTAL stage cap; 10 min reserve. Ends earlier after <=2 passes or early stopping.
EPOCHS = 2
BATCH = 2
ACCUM = 16
CTX = 512
LR = 3e-5
SEED = 42
EXPECTED_SFT_MANIFEST = {digest!r}
'''
nb={'cells':[],'metadata':cpt['metadata'],'nbformat':4,'nbformat_minor':5}
def cell(kind,s):
 d={'cell_type':kind,'id':hashlib.sha256(s.encode()).hexdigest()[:12],'metadata':{},'source':s.splitlines(keepends=True)}
 if kind=='code':d.update(execution_count=None,outputs=[])
 nb['cells'].append(d)
cell('markdown','# Stage 2/2 — own 319M human conversation + extractive grounding SFT\n\nUses ONLY the owned Stage-1 best weights, own BPE and the hash-pinned human-target dataset. No pretrained weights, external LLM/API, teacher, classifier, embeddings, synthetic dialogue/persona, QPU, or FBSC. Fresh SFT AdamW is intentional; all prompt/history/FACTS/pad tokens are masked.\n\nInputs: completed Stage-1 cooldown notebook OUTPUT, `lanneryen/jarvis-human-sft`, existing `lanneryen/jarvis-data-medium` (legacy validation only). GPU T4 ×2 environment; this trainer uses one CUDA device. Internet OFF. Default RUN_TRAINING=False is preflight only. Total cap 3.75h, normally much shorter for two passes through the curated pilot. No automatic serving promotion.\n')
cell('code',imports);cell('code',config);cell('code',model);cell('code',helpers);cell('code',(O/'sft_body.py').read_text())
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'<sft-notebook>','exec')
(O/'jarvis_medium_human_sft.ipynb').write_text(json.dumps(nb,indent=1));print('SFT notebook bytes',(O/'jarvis_medium_human_sft.ipynb').stat().st_size,'manifest',digest,'payload_bytes',sum(x['bytes']for x in m['files']))
