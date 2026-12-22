from pathlib import Path
import json,hashlib,zipfile
O=Path(__file__).parent
out=[]
for folder,manifest,zname,compression in [('jarvis-medium-resume','MANIFEST.json','jarvis-medium-resume_UPLOAD.zip',zipfile.ZIP_STORED),('jarvis-human-sft','SFT_MANIFEST.json','jarvis-human-sft_UPLOAD.zip',zipfile.ZIP_DEFLATED)]:
 p=O/folder;m=json.loads((p/manifest).read_text());names=[r['file']for r in m['files']]+[manifest];assert len(names)==len(set(names));assert all('/'not in n and '.box-store-snap-'not in n for n in names)
 tmp=O/(zname+'.tmp')
 with zipfile.ZipFile(tmp,'w',compression=compression,allowZip64=True)as z:
  for n in names:z.write(p/n,arcname=n)
 with zipfile.ZipFile(tmp)as z:
  assert z.namelist()==names and z.testzip()is None
  for r in m['files']:
   with z.open(r['file'])as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
 tmp.replace(O/zname)
 with (O/zname).open('rb')as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 row={'path':str(O/zname),'bytes':(O/zname).stat().st_size,'sha256':h,'members':names};out.append(row);print(json.dumps(row),flush=True)
for n in ['jarvis_medium_continue.ipynb','jarvis_medium_human_sft.ipynb']:
 p=O/n;out.append({'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(O/'UPLOAD_MANIFEST.json').write_text(json.dumps(out,indent=2))
