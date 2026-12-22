"""Local SQLite FTS5/BM25 excerpt retrieval. Text is evidence, never instructions."""
import sqlite3,re,json
from pathlib import Path
from .understanding import words
H=Path(__file__).resolve().parent.parent
class Library:
 def __init__(self,path=None):
  self.path=Path(path or H/'knowledge/library.sqlite');self.db=sqlite3.connect(str(self.path),check_same_thread=False) if self.path.exists() else None
 def search(self,q,k=8):
  if not self.db:return []
  ts=sorted(words(q));ts=[x for x in ts if len(x)>2 and not x.isdigit()][:16]
  if not ts:return []
  expr=' OR '.join('"'+x.replace('"','')+'"' for x in ts)
  rows=self.db.execute('SELECT id,title,body,source,license,snapshot,bm25(chunks,0,3,1,0,0,0) AS score FROM chunks WHERE chunks MATCH ? ORDER BY score LIMIT ?', (expr,k)).fetchall()
  return [dict(zip(['id','subject','support','source','license','snapshot','bm25'],r)) for r in rows]
 def candidate(self,p):
  q=p['query'];qt=words(q);typ=p['expected_type']
  # A retrieval score does not establish an answer. Only explicit relation extraction below can answer.
  for r in self.search(q):
   title=r['subject'];tt=words(title)
   if not tt or not tt<=qt:continue
   text=r['support'];answer=None;attribute=p['target_slot'];atype=typ
   sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+',text) if 20<len(s)<700]
   if attribute=='description' and re.match(r'^(?:what is|what are|define|who is|who was)\b',q,re.I):
    answer=next((s for s in sentences if (tt<=words(s) or title.lower() in s.lower()) and re.search(r'\b(?:is|are|was|were|refers to)\b',s)),None)
   elif attribute in ['author','composer','artist']:
    rx={'author':r'(?:written|novel|book|play)\b.{0,30}\bby\s+([A-Z][\w .’\'-]{2,65})','composer':r'composed by\s+([A-Z][\w .’\'-]{2,65})','artist':r'(?:painting|painted)\b.{0,30}\bby\s+([A-Z][\w .’\'-]{2,65})'}[attribute]
    m=re.search(rx,text)
    if m:answer=m[1].split(' is ')[0].split(' was ')[0].strip();atype='person'
   elif typ=='date' and p['needed']['event']:
    for s in sentences:
     if re.search(p['needed']['event'],s,re.I):
      ys=re.findall(r'\b\d{4}\b',s)
      if len(set(ys))==1:answer=ys[0];break
   if answer:return {**r,'id':'library:'+r['id'],'value':answer,'type':atype,'attribute':attribute,'trusted_match':False,'retrieval':'FTS5 BM25 + explicit local relation extraction'}
  return None
