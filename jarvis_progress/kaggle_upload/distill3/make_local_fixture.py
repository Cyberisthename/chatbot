"""LOCAL SMOKE ONLY: fake DISTILL-2 D8 checkpoint (depth-pruned merged SFT3, untrained) with the real blob format. Never uploaded."""
import hashlib, os, shutil
from pathlib import Path
import torch

H = Path(__file__).resolve().parent
SRC = H.parent / 'distill2' / 'local_fixture' / 'input'
DST = H / 'local_fixture' / 'input'
# Per-file symlinks (rglob does not descend into a symlinked directory).
if DST.exists():
    shutil.rmtree(DST)
for sub in ['sft3_output', 'jarvis-human-sft', 'jarvis-human-sft2', 'jarvis-data-medium']:
    src = SRC / sub
    dest = DST / sub
    dest.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name.startswith('.'):
            continue
        link = dest / p.name
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(p.resolve(), link)

# Reuse the already-built untrained D8 stand-in weights; rewrite metadata to the DISTILL-2 best format.
src_ck = H.parent / 'distill2' / 'local_fixture' / 'input' / 'distill1_output' / 'student_D8_best.pt'
ck = torch.load(src_ck, map_location='cpu', weights_only=False)
require_keys = {'model', 'meta', 'student', 'layer_map', 'teacher', 'tokenizer_sha256'}
missing = require_keys - set(ck)
if missing:
    raise SystemExit(f'fixture source checkpoint missing {missing}')
ck['stage'] = 'distill2'
ck['step'] = 7500
ck['prereg_sha256'] = 'b1020b626539eb8b4c0b281f1fecea95cff067578d07e74d164f2264d5710368'
ck['init_checkpoint_sha256'] = '0664f73986fbf8b6e6187740198de4ef5aee9feda75076be9f85381fda130ff7'
ck['metrics'] = {'fixture': 1.0}
out_dir = DST / 'distill2_output'
out_dir.mkdir(parents=True, exist_ok=True)
p = out_dir / 'student_D8_best.pt'
torch.save(ck, p)
s = hashlib.sha256(p.read_bytes()).hexdigest()
(H / 'local_fixture' / 'FIXTURE_INIT.sha256').write_text(s + '  student_D8_best.pt (LOCAL FIXTURE, untrained DISTILL-2-format stand-in)\n')
print(s)
