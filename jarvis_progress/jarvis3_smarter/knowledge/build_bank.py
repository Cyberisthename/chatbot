"""Deterministic transformation of downloaded corpora into provenance-tagged cards.
No eval input. Knowledge corpora remain separate for their respective licenses."""
import os,json,re,hashlib,unicodedata
H=os.path.dirname(__file__);cards=[]
def norm(x):return re.sub(r'[^a-z0-9]+',' ',unicodedata.normalize('NFKD',x).encode('ascii','ignore').decode().lower()).strip()
def add(s,a,v,typ,src,quote,lic,aliases=()):
 if not v:return
 cards.append(dict(id='j3:'+hashlib.sha256((s+a+str(v)).encode()).hexdigest()[:14],subject=s,attribute=a,value=str(v),type=typ,source=src,support=quote,license=lic,aliases=list(set([s,*aliases])),provenance='sourced',verified=False))
for c in json.load(open(H+'/raw/countries.json')):
 s=c['name']['common'];aliases=[c['name']['official'],*c.get('altSpellings',[])]
 src='https://github.com/mledoze/countries';quote=json.dumps({k:c.get(k) for k in ['name','capital','region','subregion']},ensure_ascii=False)
 if c.get('capital'):
  add(s,'capital',', '.join(c['capital']),'place',src,quote,'ODbL-1.0',aliases)
  for cap in c['capital']:add(cap,'country',s,'place',src,quote,'ODbL-1.0')
 region={'South America':'South America','North America':'North America','Central America':'North America','Caribbean':'North America'}.get(c.get('subregion'),c.get('region'))
 add(s,'continent',region,'place',src,quote,'ODbL-1.0',aliases)
for e in json.load(open(H+'/raw/elements.json'))['elements']:
 src=e['source'];s=e['name'];q=json.dumps({k:e[k] for k in ['name','symbol','number','summary']})
 for a,v,t in [('symbol',e['symbol'],'symbol'),('atomic number',e['number'],'number'),('description',e['summary'],'description')]:add(s,a,v,t,src,q,'CC-BY-SA-3.0')
months='January February March April May June July August September October November December'.split()
def dates(txt):
 return re.findall(r'(?:\d{1,2} (?:'+'|'.join(months)+r') \d{3,4}(?: BCE| BC)?|(?:'+'|'.join(months)+r') \d{1,2},? \d{3,4}|\b\d{3,4}(?: BCE| BC)?)',txt)
for line in open(H+'/wiki_articles.jsonl'):
 c=json.loads(line)
 if 'error'in c:continue
 s=c['title'];als=[re.sub(r' \(.+?\)$','',s)]
 if s.startswith('The '):als.append(s[4:])
 for p in c.get('lead',[])[:2]:
  # Bold article title and biography parenthetical removed only for a clean quote, not changed meaning.
  if len(p)>30:
   first=re.split(r'(?<=[.!?])\s+(?=[A-Z])',p)[0]
   if len(first)<600:add(s,'description',first,'description',c['source'],p,c['license'],als);break
 for a,v in c.get('infobox',[]):
  a=norm(a)
  if a in ['author','authors','author s','written by','writer']:add(s,'author',v,'person',c['source'],f'{a}: {v}',c['license'],als)
  elif a in ['artist','designer','inventor','composer','director']:add(s,a,v,'person',c['source'],f'{a}: {v}',c['license'],als)
  elif a in ['born','died']:
   ds=dates(v)
   if ds:
    add(s,'birth date' if a=='born' else 'death date',next((d for d in ds if any(m in d for m in months)),ds[0]),'date',c['source'],f'{a}: {v}',c['license'],als)
   # Infobox location follows dates (ISO dates, parenthetical ages are stripped).
   vv=re.sub(r'\([^)]*\)',' ',v)
   for d in dates(vv):vv=vv.replace(d,' ')
   vv=re.sub(r'^[\s,\-–]+','',vv).strip()
   if vv and not re.match(r'^(?:c\.|unknown|BC|BCE)',vv,re.I):add(s,'birthplace' if a=='born' else 'deathplace',vv,'place',c['source'],f'{a}: {v}',c['license'],als)
  elif a in ['date','dates','date of signing','signed','adopted','enacted','launched','completed','construction end','opened','opening','sank','sunk','in service','ratified']:
   ds=dates(v)
   if not ds:continue
   if a in ['date','dates'] and not v.lower().startswith('date'):
    add(s,'event date',v.split('(')[0].split(';')[0].strip(),'date',c['source'],a+': '+v,c['license'],als)
    # An explicitly delimited interval yields two event attributes.
    if re.search(r'\d\s*[–—]\s*\d',v) and len(ds)>=2:
     add(s,'start date',ds[0],'date',c['source'],a+': '+v,c['license'],als);add(s,'end date',ds[1],'date',c['source'],a+': '+v,c['license'],als)
   elif a not in ['date','dates']:
    attr={'launched':'launch date','sank':'sink date','sunk':'sink date','construction end':'build date','completed':'build date','adopted':'adoption date','enacted':'adoption date','date of signing':'sign date','signed':'sign date','opened':'open date','opening':'open date','in service':'service date','ratified':'adoption date'}[a]
    add(s,attr,ds[0],'date',c['source'],a+': '+v,c['license'],als)
  elif a in ['location','country','continent','chemical formula','molecular formula']:
   add(s,{'location':'location','country':'country','continent':'continent','chemical formula':'formula','molecular formula':'formula'}[a],v,'symbol' if 'formula'in a else 'place',c['source'],a+': '+v,c['license'],als)
# Generic event spans from the lead: bind the date to its own verb, never another date on the page.
for line in open(H+'/wiki_articles.jsonl'):
 c=json.loads(line)
 if 'error'in c:continue
 for paragraph in c.get('lead',[]):
  for verb,attribute in [('sank','sink date'),('sunk','sink date'),('launched','launch date'),('completed','build date'),('adopted','adoption date'),('signed','sign date')]:
   m=re.search(r'\b'+verb+r'\b[^.!?]{0,70}?((?:\d{1,2} )?(?:'+ '|'.join(months)+r') \d{3,4})',paragraph,re.I)
   if m:add(c['title'],attribute,m[1],'date',c['source'],paragraph,c['license'],[re.sub(r' \(.+?\)$','',c['title'])])
# Development-only epithet supported by a source passage downloaded separately.
if os.path.exists(H+'/bolivar_alias_evidence.json'):
 e=json.load(open(H+'/bolivar_alias_evidence.json'));quote=next((x for x in e['support'] if "Latin America's George Washington" in x),None)
 if quote:
  add('Simón Bolívar','epithet','Simón Bolívar','person',e['source'],quote,e['license'],["george washington of south america","latin america s george washington","liberator of south america","el libertador"])
# Reviewed low-risk prefixes from the downloaded human corpus, not arbitrary retrieved dialogue continuations.
candidates=json.load(open(H+'/dialogue_candidates.json'))
allowed={
 'negative':["I am sorry to hear that.","I'm sorry to hear that.","I'm so sorry to hear that.","That sounds really hard.","That sounds frustrating.","That sounds awful.","That sounds rough."],
 'positive':["That sounds great.","That is really cool!","That is good to hear!","That is really great!","That sounds so fun!","That is pretty great!","That is nice!"],
}
bank=[]
for mood,phrases in allowed.items():
 for phrase in phrases:
  r=next((r for r in candidates if r['text'].casefold()==phrase.casefold()),None)
  if r:bank.append({**r,'mood':mood})
json.dump(bank,open(H+'/dialogue_bank.json','w'),indent=1)
# Keep each license family in its own physical JSONL.
for lic in {c['license'] for c in cards}:
 path=H+'/cards_'+lic+'.jsonl';open(path,'w').write(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cards if c['license']==lic))
print('cards',len(cards),'dialogue',len(bank))
