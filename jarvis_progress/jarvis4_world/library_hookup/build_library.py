"""Offline-only derivative index. Never reads evals. Retains licenses and snapshots."""
import re,json,sqlite3,hashlib,bz2,xml.etree.ElementTree as ET,datetime,zoneinfo
from pathlib import Path
from collections import Counter
from urllib.parse import quote
H=Path(__file__).resolve().parent;J=H.parent;K=H/'knowledge';old=J/'knowledge';raw=old/'raw';counts=Counter();db=sqlite3.connect(K/'passages.sqlite')
db.execute('CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED,title,body,source UNINDEXED,license UNINDEXED,snapshot UNINDEXED,kind UNINDEXED, tokenize="unicode61 remove_diacritics 2")')
db.execute('CREATE TABLE definitions(term TEXT, value TEXT, source TEXT, license TEXT, snapshot TEXT, module TEXT)');db.execute('CREATE INDEX deft ON definitions(term)')
def txt(s):return re.sub(r'\s+',' ',s).strip()
def sentences(s):return [x.strip() for x in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"(])',txt(s)) if x.strip()]
def put(title,body,source,lic,snap,kind):
 body=txt(body)
 if len(body)<45:return
 chunks=[];part=''
 for sent in sentences(body):
  if len(sent)>2200:continue # Never split a sentence into a false standalone claim.
  if len(part)+len(sent)>1100 and part:chunks.append(part);part=''
  part+=((' 'if part else '')+sent)
 if part:chunks.append(part)
 for i,body in enumerate(chunks):
  ident=hashlib.sha256((source+title+body).encode()).hexdigest()[:24];db.execute('INSERT INTO passages VALUES(?,?,?,?,?,?,?)',(ident,title,body,source,lic,snap,kind));counts[kind]+=1

def clean(s):
 s=re.sub(r'<!--.*?-->|<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>','',s,flags=re.S|re.I)
 for _ in range(8):s=re.sub(r'\{\{[^{}]*\}\}','',s,flags=re.S)
 s=re.sub(r'\[\[(?:File|Image|Category):.*?\]\]','',s,flags=re.I);s=re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]+)\]\]',r'\1',s);s=re.sub(r'\[https?://[^ ]+ ([^\]]+)\]',r'\1',s);s=re.sub(r'<[^>]+>|\'{2,}|^\*+|^=+.*?=+$',' ',s,flags=re.M);return s
articles=0
with bz2.open(raw/'simplewiki-20261101.xml.bz2','rb') as f:
 for _,el in ET.iterparse(f,events=('end',)):
  if not el.tag.endswith('}page'):continue
  def val(tag):return next((x.text for x in el if x.tag.endswith('}'+tag)),None)
  title=val('title') or '';ns=val('ns');body=next((x.text for x in el.iter() if x.tag.endswith('}text')),'') or '';rev=next((x.text for x in el.iter() if x.tag.endswith('}timestamp')),'2026-11-01')
  if ns=='0' and not body.lstrip().lower().startswith('#redirect') and ':'not in title and len(clean(re.split(r'\n==',body)[0]))>150:
   # Bounded full article, not only two lead chunks. Paragraphs retain sentence boundaries.
   source='https://simple.wikipedia.org/wiki/'+quote(title.replace(' ','_'));body=clean(body[:24000]);
   for para in re.split(r'\n\s*\n|\n(?=[^\s])',body):put(title,para,source,'CC-BY-SA-4.0','2026-11-01 / revision '+rev,'simplewiki')
   articles+=1
  el.clear()
  if articles>=30000:break
  if articles and articles%5000==0:print('Wiki',articles,dict(counts),flush=True)
db.commit();print('Wiki done',articles,dict(counts),flush=True)
manifest=json.loads((old/'DOWNLOADS.json').read_text());books=0;definitions=0
for rec in manifest:
 if rec.get('kind')!='openstax' or rec.get('error'):continue
 for file in (J/rec['path']).glob('*.xml'):
  try:root=ET.parse(file).getroot()
  except ET.ParseError:continue
  books+=1;title=next((' '.join(e.itertext()) for e in root if e.tag.endswith('}title')),rec['repo']);content=next((e for e in root if e.tag.endswith('}content')),None);uid=next((txt(''.join(e.itertext())) for e in root.iter() if e.tag.endswith('}uuid')),file.stem);snap=rec['snapshot'];source=rec['source']+'#module='+uid
  # No teacher-support prompts, assessment options, solutions, captions, metadata, or bibliography.
  def walk(node,section):
   tag=node.tag.split('}')[-1]
   if tag in ['exercise','problem','solution','example','note','figure','table','metadata','references','caption']:return
   if tag=='section':section=next((txt(''.join(c.itertext())) for c in node if c.tag.endswith('}title')),section)
   if tag=='para':put(title+' — '+section,txt(''.join(node.itertext())),source,rec['license'],snap,'openstax');return
   for c in node:walk(c,section)
  if content is not None:walk(content,title)
  # Explicit glossary definitions are separate from arbitrary word-overlap passages.
  for d in root.iter():
   if d.tag.split('}')[-1]!='definition':continue
   term=next((txt(''.join(x.itertext())) for x in d if x.tag.endswith('}term')),None);meaning=next((txt(''.join(x.itertext())) for x in d if x.tag.endswith('}meaning')),None)
   if term and meaning and len(meaning)<1000:
    value=term+' — '+meaning;db.execute('INSERT INTO definitions VALUES(?,?,?,?,?,?)',(term.casefold(),value,source,rec['license'],snap,title));definitions+=1;put(term,value,source,rec['license'],snap,'openstax_glossary')
 db.commit()
 print('Book',rec['repo'],'modules',books,'glossary',definitions,dict(counts),flush=True)
for file in ['targeted_articles.jsonl','tutor_sources.jsonl']:
 for line in (old/file).read_text().splitlines():
  a=json.loads(line)
  if a.get('lead'):put(a['title'],' '.join(a['lead']),a['source'],a['license'],a.get('downloaded_at',''),'targeted')
# A second structured source fills slots omitted by old J3 cards. No hand-written answer list.
countries=json.loads(Path('/workspace/jarvis/jarvis3_smarter/knowledge/raw/countries.json').read_text());cards=[];stamp='Existing J3 downloaded mledoze/countries snapshot; see inherited DOWNLOADS.json'
for c in countries:
 name=c['name']['common'];aliases=list(dict.fromkeys([name,c['name']['official']]+[x for x in c.get('altSpellings',[]) if len(x)>3]))
 for slot,typ,vals in [('capital','place',c.get('capital',[])),('currency','currency',[v['name'] for v in c.get('currencies',{}).values()]),('language','language',list(c.get('languages',{}).values()))]:
  if not vals:continue
  value=', '.join(vals);support=json.dumps({k:c.get(k) for k in ['name',{'capital':'capital','currency':'currencies','language':'languages'}[slot]]},ensure_ascii=False)
  cards.append({'id':'country:'+c['cca3']+':'+slot,'subject':name,'aliases':aliases,'attribute':slot,'type':typ,'value':value,'support':support,'source':'https://github.com/mledoze/countries/blob/master/countries.json','license':'ODbL-1.0','snapshot':stamp,'provenance':'sourced','relation':'typed_field','trusted_match':True})
# Wikidata: preserve actual typed claims, no Q-id turned into a name and no expired qualifiers.
entities={}
for p in raw.glob('Q*.json'):
 for key,e in json.loads(p.read_text()).get('entities',{}).items():entities[key]=e
labels={qid:e.get('labels',{}).get('en',{}).get('value',qid) for qid,e in entities.items()}
wdcounts=Counter();unresolved=set()
for qid,e in entities.items():
 subject=labels[qid]
 for prop,slot,typ in [('P36','capital','place'),('P37','language','language'),('P38','currency','currency'),('P569','birth date','date'),('P570','death date','date'),('P580','start date','date'),('P582','end date','date'),('P571','found date','date')]:
  vals=e.get('claims',{}).get(prop,[]);preferred=any(v.get('rank')=='preferred' for v in vals)
  for st in vals:
   if st.get('rank')=='deprecated' or preferred and st.get('rank')!='preferred':continue
   quals=st.get('qualifiers',{})
   if slot in ['capital','language','currency'] and 'P582'in quals:continue
   v=st.get('mainsnak',{}).get('datavalue',{}).get('value');value=None
   if isinstance(v,dict) and 'time'in v:value=v['time'].lstrip('+').split('T')[0]
   elif isinstance(v,dict) and v.get('id') in labels:value=labels[v['id']]
   elif isinstance(v,dict) and v.get('id'):unresolved.add(v['id'])
   if not value:continue
   cards.append({'id':'wd:'+st.get('id',qid+prop),'subject':subject,'aliases':[subject]+[a['value'] for a in e.get('aliases',{}).get('en',[]) if len(a['value'])>3],'attribute':slot,'type':typ,'value':value,'support':f'{subject} — {slot}: {value}. Wikidata statement {st.get("id")}; qualifiers retained.','source':'https://www.wikidata.org/wiki/'+qid,'license':'CC0-1.0','snapshot':e.get('modified'),'qualifiers':quals,'references':st.get('references',[]),'relation':'typed_claim','provenance':'sourced','trusted_match':True});wdcounts[slot]+=1
(K/'typed_cards.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cards));(K/'unresolved_wikidata_labels.json').write_text(json.dumps(sorted(unresolved)))
db.execute('INSERT INTO passages(passages) VALUES("optimize")');db.commit();db.close();summary={'built_at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'simplewiki_articles':articles,'book_modules':books,'glossary_definitions':definitions,'passages':dict(counts),'total_passages':sum(counts.values()),'typed_cards':len(cards),'wikidata_resolved_slots':dict(wdcounts),'unresolved_wikidata_entities':len(unresolved),'sqlite_bytes':(K/'passages.sqlite').stat().st_size,'duplicate_raw_bytes':0,'note':'Reuses frozen source downloads. Full bounded Wiki articles and textbook paragraphs/glossaries, excluding assessments; no network, embeddings, or model.'};(K/'SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
