"""Add the sha256 of the decompressed examples.jsonl (Kaggle may unpack .gz uploads) to SFT2_MANIFEST.json, then build both notebooks."""
import json,gzip,hashlib,subprocess
from pathlib import Path
H=Path(__file__).parent;D=H/'jarvis-human-sft2';m=json.loads((D/'SFT2_MANIFEST.json').read_text())
for f in m['files']:
 if f['file']=='examples.jsonl.gz':f['unpacked_sha256']=hashlib.sha256(gzip.open(D/f['file'],'rb').read()).hexdigest()
(D/'SFT2_MANIFEST.json').write_text(json.dumps(m,indent=2));print('manifest',hashlib.sha256((D/'SFT2_MANIFEST.json').read_bytes()).hexdigest())
