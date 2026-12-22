"""Stage2 offline library builder, only after the verifier exists. Never reads eval files."""
import json,re,hashlib,bz2,sqlite3,xml.etree.ElementTree as ET,requests,datetime,zoneinfo
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent;K=H/'knowledge';R=K/'raw';db=sqlite3.connect(K/'library.sqlite');db.execute('DROP TABLE IF EXISTS chunks');db.execute('CREATE VIRTUAL TABLE chunks USING fts5(id UNINDEXED,title,body,source UNINDEXED,license UNINDEXED,snapshot UNINDEXED)');counts={};n=0

def insert(title,text,source,license,snapshot,kind,maxchunks=3):
 global n
 text=re.sub(r'\s+',' ',text).strip()
 if len(text)<100:return
 for j in range(0,min(len(text),1400*maxchunks),1400):
  body=text[j:j+1600]
  if len(body)<100:continue
  ident=hashlib.sha256((kind+title+str(j)).encode()).hexdigest()[:20];db.execute('INSERT INTO chunks VALUES(?,?,?,?,?,?)',(ident,title,body,source,license,snapshot));n+=1;counts[kind]=counts.get(kind,0)+1

def clean(s):
 s=re.sub(r'<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>','',s,flags=re.S|re.I)
 for _ in range(5):s=re.sub(r'\{\{[^{}]*\}\}','',s,flags=re.S)
 s=re.sub(r'\[\[(?:File|Image|Category):.*?\]\]','',s,flags=re.I);s=re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]+)\]\]',r'\1',s);s=re.sub(r'\[https?://[^ ]+ ([^\]]+)\]',r'\1',s);s=re.sub(r'<[^>]+>|\'{2,}|^\*+|^=+.*?=+$',' ',s,flags=re.M)
 return s
p=R/'simplewiki-20261101.xml.bz2';ns='{http://www.mediawiki.org/xml/export-0.11/}';articles=0
if p.exists():
 with bz2.open(p,'rb') as f:
  for event,el in ET.iterparse(f,events=('end',)):
   if el.tag.endswith('}page'):
    def val(tag):return next((x.text for x in el if x.tag.endswith('}'+tag)),None)
    title=val('title') or '';namespace=val('ns');text=next((x.text for x in el.iter() if x.tag.endswith('}text')),'') or '';rev=next((x.text for x in el.iter() if x.tag.endswith('}timestamp')),'2026-11-01')
    if namespace=='0' and not text.lstrip().lower().startswith('#redirect') and ':'not in title:
     lead=re.split(r'\n==',text)[0];body=clean(lead)
     if len(body)>150:
      insert(title,body,'https://simple.wikipedia.org/wiki/'+requests.utils.quote(title.replace(' ','_')),'CC-BY-SA-4.0','2026-11-01 / revision '+rev,'simplewiki',2);articles+=1
    el.clear()
    if articles and articles%5000==0:print('SimpleWiki articles',articles,'chunks',n,flush=True)
    if articles>=30000:break
 db.commit()
# Text-only historical CC-BY book snapshots, license-verified by downloader.
manifest=json.loads((K/'DOWNLOADS.json').read_text())
for rec in manifest:
 if rec.get('kind')!='openstax' or rec.get('error'):continue
 for file in (H/rec['path']).glob('*.xml'):
  try:
   root=ET.parse(file).getroot();title=next((' '.join(e.itertext()) for e in root if e.tag.endswith('}title')),rec['repo']);body=' '.join(root.itertext());insert(title,body,rec['source'],rec['license'],rec['snapshot'],'openstax',6)
  except ET.ParseError:pass
 db.commit()
# Ethics background, already downloaded targeted source set.
for line in (K/'targeted_articles.jsonl').read_text().splitlines():
 a=json.loads(line)
 if a.get('lead'):insert(a['title'],' '.join(a['lead']),a['source'],a['license'],a.get('downloaded_at',''), 'targeted',3)
# Bounded Wikidata subset: structured types and dates; do not infer current officeholders from expired qualifiers.
ids=['Q361','Q362','Q6534','Q178561','Q9682','Q8023','Q7186','Q7249','Q5582','Q762','Q937','Q7186','Q10225','Q9581','Q254','Q8016','Q76','Q6279','Q30','Q17','Q16','Q142','Q183','Q38','Q148','Q668','Q155','Q408','Q114','Q794','Q29','Q34','Q33','Q159','Q664','Q869','Q881','Q884','Q1008','Q79','Q414','Q60','Q1490','Q84','Q90','Q1748','Q3130','Q1124','Q3604','Q8686','Q2841','Q3630','Q1065']
def wd(qid):
 u=f'https://www.wikidata.org/wiki/Special:EntityData/{qid}.json'
 try:
  r=requests.get(u,headers={'User-Agent':'JarvisOfflineResearch/4'},timeout=25);r.raise_for_status();p=R/(qid+'.json');p.write_bytes(r.content);return r.json()['entities'][qid]
 except Exception as e:print('Wikidata source miss',qid,str(e),flush=True);return None
entities=[x for x in ThreadPoolExecutor(max_workers=4).map(wd,sorted(set(ids))) if x];by={x['id']:x for x in entities};labels={k:v.get('labels',{}).get('en',{}).get('value',k) for k,v in by.items()};cards=[]
for e in entities:
 title=labels[e['id']];src='https://www.wikidata.org/wiki/'+e['id'];claims=e.get('claims',{})
 for prop,attribute,typ in [('P569','birth date','date'),('P570','death date','date'),('P580','start date','date'),('P582','end date','date'),('P571','found date','date'),('P36','capital','place'),('P17','country','place'),('P19','birthplace','place'),('P31','instance of','type')]:
  for st in claims.get(prop,[]):
   if st.get('rank')=='deprecated':continue
   v=st.get('mainsnak',{}).get('datavalue',{}).get('value');value=None
   if isinstance(v,dict) and 'time'in v:value=v['time'].lstrip('+').split('T')[0]
   elif isinstance(v,dict) and v.get('id') in labels:value=labels[v['id']]
   if not value:continue
   card={'id':'wikidata:'+st.get('id',e['id']+prop),'subject':title,'aliases':[title]+[a['value'] for a in e.get('aliases',{}).get('en',[])],'attribute':attribute,'type':typ,'value':value,'support':f'{title} — {attribute}: {value}. Wikidata claim {st.get("id")}; qualifiers retained in raw snapshot.','source':src,'license':'CC0-1.0','snapshot':e.get('modified'),'qualifiers':st.get('qualifiers',{}),'references':st.get('references',[]),'verified':False,'provenance':'sourced'};cards.append(card);insert(title,card['support'],src,'CC0-1.0',e.get('modified',''),'wikidata',1)
(K/'wikidata_cards.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cards));db.commit();db.execute('INSERT INTO chunks(chunks) VALUES("optimize")');db.commit();db.close()
# Permissive dialogue data kept offline; only exact safe standalone acknowledgement prefixes used.
p=R/'taskmaster.json';bank=[]
if p.exists():
 data=json.loads(p.read_text());allowed={'Sure.','Okay.','Thank you.','You are welcome.','Sounds good.','Great.','Absolutely.'}
 for conv in data:
  for u in conv.get('utterances',[]):
   text=u.get('text','').strip()
   if text in allowed and text not in [x['text'] for x in bank]:bank.append({'text':text,'conversation_id':conv.get('conversation_id'),'license':'CC-BY-4.0','source':'https://github.com/google-research-datasets/Taskmaster','role':'acknowledgement only; no factual corpus responses executed'})
(K/'permissive_dialogue_bank.json').write_text(json.dumps(bank,indent=2));summary={'built_at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'simplewiki_articles':articles,'chunks':counts,'total_chunks':n,'wikidata_entities':len(entities),'wikidata_cards':len(cards),'permissive_dialogue_prefixes':len(bank),'sqlite_bytes':(K/'library.sqlite').stat().st_size,'text_and_raw_bytes':sum(p.stat().st_size for p in K.rglob('*') if p.is_file()),'note':'BM25 excerpt bank, not learned understanding; no embedding weights or hosted calls.'};(K/'LIBRARY_SUMMARY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
