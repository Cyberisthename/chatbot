"""Offline public-source downloader. No model, auth, code execution or answer-time use."""
import requests,hashlib,json,datetime,zoneinfo,tarfile,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent;R=H/'knowledge/raw';R.mkdir(exist_ok=True);lock=threading.Lock();records=[]
def record(x):
 with lock:
  records.append(x);(H/'knowledge/DOWNLOADS.json').write_text(json.dumps(records,indent=2));print(json.dumps(x),flush=True)
def get(u,**kw):return requests.get(u,headers={'User-Agent':'JarvisOfflineResearch/4 (personal educational dataset download)'},timeout=(15,90),**kw)
def dump():
 u='https://dumps.wikimedia.org/simplewiki/20261101/simplewiki-20261101-pages-articles.xml.bz2';p=R/'simplewiki-20261101.xml.bz2'
 try:
  r=get(u,stream=True);r.raise_for_status();n=0;h=hashlib.sha256()
  with p.open('wb') as f:
   for c in r.iter_content(1024*1024):
    n+=len(c)
    if n>550*1024**2:raise ValueError('dump exceeds size cap')
    f.write(c);h.update(c)
    if n%(30*1024**2)<1024*1024:print('SimpleWiki bytes',n,flush=True)
  record(dict(kind='simplewiki',url=u,path=str(p.relative_to(H)),bytes=n,sha256=h.hexdigest(),license='CC-BY-SA-4.0',snapshot='2026-11-01'))
 except Exception as e:record(dict(kind='simplewiki',error=str(e),url=u))
def book(repo):
 try:
  meta=get(f'https://api.github.com/repos/openstax/{repo}/commits',params={'until':'2025-01-01T00:00:00Z','per_page':1});meta.raise_for_status();sha=meta.json()[0]['sha']
  lic=get(f'https://raw.githubusercontent.com/openstax/{repo}/{sha}/LICENSE');lic.raise_for_status()
  if 'Attribution 4.0' not in lic.text or 'NonCommercial' in lic.text:raise ValueError('Historical snapshot is not confirmed CC BY 4.0')
  dest=R/repo;dest.mkdir(exist_ok=True);(dest/'LICENSE').write_text(lic.text);n=0;b=0
  u=f'https://codeload.github.com/openstax/{repo}/tar.gz/{sha}';r=get(u,stream=True);r.raise_for_status()
  # Stream book archive. Keep only text content, never code/assets; no checkout or extraction traversal.
  with tarfile.open(fileobj=r.raw,mode='r|gz') as tf:
   for m in tf:
    if m.isfile() and m.size<2*1024**2 and (m.name.endswith('.cnxml') or '/collections/' in m.name and m.name.endswith('.xml')):
     dat=tf.extractfile(m).read();out=dest/(hashlib.sha256(m.name.encode()).hexdigest()[:20]+'.xml');out.write_bytes(dat);n+=1;b+=len(dat)
  record(dict(kind='openstax',repo=repo,snapshot=sha,source=u,license='CC-BY-4.0',license_url=f'https://raw.githubusercontent.com/openstax/{repo}/{sha}/LICENSE',text_files=n,text_bytes=b,path=str(dest.relative_to(H)),note='Pre-2025 explicitly CC-BY snapshot; current updated editions may be NC-SA. Text-only derivative, no images.'))
 except Exception as e:record(dict(kind='openstax',repo=repo,error=str(e)))
def dialogue():
 base='https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/'
 try:
  l=get(base+'LICENSE');l.raise_for_status()
  if not('Attribution 4.0' in l.text or 'CC BY 4.0' in l.text):raise ValueError('license unconfirmed')
  (R/'taskmaster-LICENSE').write_text(l.text);r=get(base+'TM-1-2019/woz-dialogs.json');r.raise_for_status();p=R/'taskmaster.json';p.write_bytes(r.content)
  record(dict(kind='dialogue',source=base+'TM-1-2019/woz-dialogs.json',license='CC-BY-4.0',bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest(),path=str(p.relative_to(H)),note='Human task-oriented dialogues, not general empathy. Only safe acknowledgement prefixes eligible.'))
 except Exception as e:record(dict(kind='dialogue',error=str(e)))
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(lambda f:f(),[dump,lambda:book('osbooks-physics'),lambda:book('osbooks-biology-bundle'),lambda:book('osbooks-chemistry-bundle'),lambda:book('osbooks-us-history'),dialogue]))
