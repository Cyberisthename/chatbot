"""LOCAL SMOKE ONLY: per-file symlinks to the existing DISTILL-2 fixture inputs (SFT3 output + hash-pinned human datasets). No student checkpoint — D12 is built from the teacher. Never uploaded."""
import os, shutil
from pathlib import Path
H = Path(__file__).resolve().parent
SRC = H.parent / 'distill2' / 'local_fixture' / 'input'
DST = H / 'local_fixture' / 'input'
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
        os.symlink(p.resolve(), link)
print('fixture inputs ready', DST)
