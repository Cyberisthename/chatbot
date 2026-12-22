"""Typed, event-bound offline retrieval. Unmatched words are NOT globally spell-corrected."""
import re,json,unicodedata,collections,math,difflib
from pathlib import Path
H=Path(__file__).resolve().parent.parent
STOP=set('the a an of in on at to and or for by from as is are was were be been who what which when where whom whose did does do has have had it its this that these those please tell me you i can could would should name give need just person year date city country called known credited responsible behind author writer wrote novel book penned created composed with us about came come happen happens'.split())
REPLACE={'inventd':'invented','capitol':'capital','wen':'when','wat':'what','wats':'what is','whats':'what is','whos':'who is','ww2':'world war ii','ww1':'world war i','n':'and','second world war':'world war ii','first world war':'world war i','launching':'launch','launched':'launch','sinking':'sink','sank':'sink','sunk':'sink','born':'birth','died':'death','begin':'start','began':'start','ended':'end','ending':'end','adopted':'adoption','signed':'sign','built':'build','completed':'build','capitol':'capital'}
def norm(s):
 s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower()
 s=re.sub(r"['’]s\b",' ',s);s=re.sub(r'[^a-z0-9]+',' ',s)
 for a,b in sorted(REPLACE.items(),key=lambda x:-len(x[0])):s=re.sub(r'\b'+a+r'\b',b,s)
 return re.sub(r'\s+',' ',s).strip()
def tokens(q):return set(norm(q).split())-STOP
EVENTS={'birth date':r'\bbirth\b','death date':r'\bdeath\b','launch date':r'\blaunch\b','sink date':r'\bsink\b|go down','start date':r'\bstart\b|break out','end date':r'\bend\b|over|finish','adoption date':r'\badoption\b','sign date':r'\bsign\b','build date':r'\bbuild\b|construct','open date':r'\bopen\b'}
def attr(q):
 t=norm(q)
 if re.search(r'\bwhen\b|\bwhat year\b|\bwhich year\b|\bin what year\b|\bdate\b',t):
  # For contrast questions, use the requested clause before "not/as opposed".
  t=re.split(r'\b(?:as opposed|rather than|not its|instead of)\b',t)[0]
  for a,r in EVENTS.items():
   if re.search(r,t):return a
  return 'event date'
 if re.search(r'\bwhere\b.*\bbirth\b|birthplace',t):return 'birthplace'
 if re.search(r'\bwhere\b.*\bdeath\b',t):return 'deathplace'
 if re.search(r'\bauthor\b|\bwriter\b|\bwrote\b|\bwrite\b|\bwritten\b|\bpenned\b',t):return 'author'
 if re.search(r'\bwho\b.*\b(?:invent|invented)\b',t):return 'inventor'
 if re.search(r'\bwho\b.*\bpaint',t):return 'artist'
 if re.search(r'\bwho\b.*\b(?:composed|compose)\b',t):return 'author' if 'play'in t else 'composer'
 if re.search(r'\bcapital\b',t):return 'capital'
 if re.search(r'\bcontinent\b',t):return 'continent'
 if re.search(r'\bwhat country\b|\bwhich country\b|\bcountry\b.*\b(?:contains|home|belongs)\b',t):return 'country'
 if re.search(r'\bwhere\b',t):return 'location'
 if re.search(r'\bformula\b',t):return 'formula'
 if re.search(r'\bsymbol\b',t):return 'symbol'
 if re.search(r'\bprotons\b|atomic number',t):return 'atomic number'
 if re.search(r'\bliberator\b|george washington.*(?:south america|latin america)',t):return 'epithet'
 if re.search(r'\bwho\b|\bwhat\b|\bdefine\b|\bmeaning\b',t):return 'description'
 return None
class Knowledge:
 def __init__(self,base_facts=()):
  self.cards=[]
  for f in sorted((H/'knowledge').glob('cards_*.jsonl')):self.cards.extend(json.loads(l) for l in f.open())
  for f in base_facts:
   if f['slot'].startswith('author of ') and not f.get('weak'):
    title=f['slot'][10:];self.cards.append(dict(id='base:'+str(f['id']),subject=title,aliases=[title],attribute='author',value=f['value'],type='person',source=str(f['card']),support=f.get('raw') or title,license='existing-local-source',provenance='sourced',verified=False))
  self.by_subject=collections.defaultdict(list);self.aliases={}
  for c in self.cards:
   key=norm(c['subject']);self.by_subject[key].append(c)
   for a in c['aliases']:
    aa=norm(a);self.aliases[aa]=key
    if aa.startswith('the '):self.aliases[aa[4:]]=key
    if aa.startswith('battle of '):self.aliases[aa[10:]]=key
    if aa.startswith('rms '):self.aliases[aa[4:]]=key
  self.aliases.update({k:v for k,v in {'norman invasion':'norman conquest','norman conquest of england':'norman conquest','declaration of independence':'united states declaration of independence'}.items() if v in self.by_subject})
  self.alias_order=sorted(self.aliases,key=len,reverse=True)
  # High-precision QA retrieval from human-authored SQuAD, not model weights.
  self.qa=[];self.inv=collections.defaultdict(set)
  raw=json.load(open(H/'knowledge/raw/squad-train.json'))
  for doc in raw['data']:
   for p in doc['paragraphs']:
    for qa in p['qas']:
     q=qa['question'];ans=qa['answers'][0]['text'];ts=tokens(q)
     if len(ts)<2:continue
     i=len(self.qa);self.qa.append({'id':'squad:'+qa['id'],'q':q,'value':ans,'tokens':ts,'attribute':attr(q),'source':'https://en.wikipedia.org/wiki/'+doc['title'],'support':p['context'],'license':'CC-BY-SA-4.0','type':'date' if re.match(r'when|what year|in what year',q,re.I) else 'person' if re.match(r'who\b',q,re.I) else 'place' if re.match(r'where\b',q,re.I) else 'description','provenance':'sourced','verified':False})
     for w in ts:self.inv[w].add(i)
 def entities(self,q):
  text=' '+norm(q)+' ';hits=[];occupied=[]
  for a in self.alias_order:
   if len(a)<3 or a in STOP:continue
   m=re.search(r'(?<!\w)'+re.escape(a)+r'(?!\w)',text)
   if m and not any(m.start()>=s and m.end()<=e for s,e in occupied):
    hits.append(self.aliases[a]);occupied.append(m.span())
  # Repair only an anchored multiword entity/title, not arbitrary unknown tokens.
  if not hits:
   words=norm(q).split()
   for a in self.alias_order:
    aw=a.split()
    if len(a)<7:continue
    for n in {len(aw),len(aw)+1}:
     for i in range(len(words)-n+1):
      candidate=' '.join(words[i:i+n]);ratio=difflib.SequenceMatcher(None,a,candidate).ratio()
      if (ratio>=.9 or (ratio>=.83 and len(aw)>=2 and aw[0]==words[i])) and (len(aw)>=2 or len(a)>=9):hits.append(self.aliases[a]);break
     if hits:break
    if hits:break
  return list(dict.fromkeys(hits))
 def get(self,entity,attribute):
  cs=[c for c in self.by_subject.get(entity,[]) if c['attribute']==attribute]
  if not cs and attribute=='event date':cs=[c for c in self.by_subject.get(entity,[]) if c['attribute']=='start date']
  if not cs:return None
  # Multiple extractions of the same relation must agree, except descriptions can be alternative quotes.
  if attribute!='description' and len({norm(c['value']) for c in cs})>1:
   # Date variants are allowed if they share the same year; prefer the shortest explicit span.
   if attribute.endswith('date'):
    years={tuple(re.findall(r'\b\d{3,4}\b',c['value'])) for c in cs}
    if len(years)==1:return min(cs,key=lambda c:len(c['value']))
   return None
  return cs[0]
 def direct(self,q):
  a=attr(q);es=self.entities(q)
  if len(es)==1 and a:
   c=self.get(es[0],a)
   if c:return c,es[0],a
   # Unknown attribute on known entity: no looser QA/date retrieval.
   return None,es[0],a
  return None,None,a
 def qa_answer(self,q):
  ts=tokens(q);a=attr(q)
  if len(ts)<2:return None
  candidates=collections.Counter(i for w in ts for i in self.inv.get(w,()))
  for i,_ in candidates.most_common(12):
   r=self.qa[i];rt=r['tokens'];over=len(ts&rt)
   # All content words must be present, no disambiguating verb discarded.
   if ts<=rt and over/len(rt)>=.85 and (not a or r['attribute']==a):
    if a and a.endswith('date') and not re.search(r'\b\d{3,4}\b',r['value']):continue
    return r
  return None
