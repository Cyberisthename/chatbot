"""Inspectable offline passage retrieval, independently typed relation extraction."""
import re,json,sqlite3,unicodedata
from collections import defaultdict
from pathlib import Path
from nltk.stem import PorterStemmer
H=Path(__file__).resolve().parent.parent;STEM=PorterStemmer()
STOP=set('what which who when where why how is are was were do does did a an the of in on at to by from and or for can could would you tell me know name please serves as national official used use city year occur take place country nation computing chemistry biology grammar geography computer security usually'.split())
def key(s):
 s=unicodedata.normalize('NFKD',s.casefold());s=''.join(c for c in s if not unicodedata.combining(c));s=re.sub(r'[^a-z0-9]+',' ',s).strip();return re.sub(r'^(?:the|a|an) ','',s)
def terms(s):return {STEM.stem(w) for w in key(s).split() if w not in STOP}
def sentences(s):return [x.strip() for x in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9“"(])',s) if 20<len(x)<1800]
def contract(p):
 q=p['query'];z=q.lower();p['library_contract']=True
 if p['intent'] not in ['FACT_QUESTION','TUTOR']:return p
 if re.match(r'^when\b',z):return p
 # Slot before entity words: a country name doesn't turn a currency/language request into a place.
 for slot,typ,rx in [('currency','currency',r'\bcurrenc(?:y|ies)\b|\bmoney.*(?:use|used)\b'),('language','language',r'\blanguage\b'),('capital','place',r'\bcapital\b')]:
  if re.search(rx,z):p.update(target_slot=slot,expected_type=typ);return p
 if re.match(r'^why\b',z):p.update(target_slot='cause',expected_type='explanation');return p
 if re.match(r'^what does\b',z) and re.search(r'\bdo\b',z):p.update(target_slot='function',expected_type='explanation');return p
 if re.match(r'^(?:what is|what are|define)\b',z):
  explicit=p['target_slot'] in ['author','composer','artist','symbol','formula','birthplace','country','continent']
  relational_head=re.search(r'\b(?:gas|organ|unit|force|pigment|molecule|protein|particle)\b.*\b(?:that|which|responsible|needed|essential)\b',z)
  if not explicit and not relational_head:p.update(target_slot='description',expected_type='description')
 return p

def target(p):
 q=p['query'].strip(' ?!.');slot=p['target_slot']
 if slot=='description':
  m=re.match(r'^(?:what is|what are|define)\s+(?:a |an |the )?(.+)',q,re.I)
 elif slot=='function':m=re.match(r'^what does\s+(?:a |an |the )?(.+?)\s+do\b',q,re.I)
 elif slot in ['author','composer','artist']:
  m=re.match(r'^who (?:wrote|composed|painted|is the (?:author|writer|composer|painter) of)\s+(.+)',q,re.I)
 else:m=None
 if not m:return None
 return re.sub(r'\s+(?:in|from|for) (?:computing|computer science|computer security|chemistry|biology|physics|grammar|river geography|geography|heat transfer)$','',m[1],flags=re.I).strip(' ?!.')

class PassageLibrary:
 def __init__(self,mode='strict'):
  self.mode=mode;self.db=sqlite3.connect('file:'+str(H/'knowledge/passages.sqlite')+'?mode=ro',uri=True,check_same_thread=False);self.cards=[json.loads(x) for x in (H/'knowledge/typed_cards.jsonl').read_text().splitlines()];self.titles=defaultdict(list);self.base=defaultdict(set);self.audit=[]
  for rowid,title in self.db.execute('SELECT rowid,title FROM passages'):
   self.titles[key(title)].append(rowid);self.base[key(re.sub(r'\s*\([^)]*\)$','',title))].add(title)
  self.glossary=defaultdict(list)
  for r in self.db.execute('SELECT term,value,source,license,snapshot,module FROM definitions'):self.glossary[key(r[0])].append(r)
  self.db.execute('PRAGMA query_only=ON')
 def typed(self,p):
  slot=p['target_slot'];q=' '+key(p['query'])+' ';hits=[]
  for c in self.cards:
   if c['attribute']!=slot:continue
   matches=[a for a in c['aliases'] if len(key(a))>2 and ' '+key(a)+' ' in q]
   if matches:hits.append((max(len(key(a)) for a in matches),c))
  if not hits:return None
  hits.sort(key=lambda x:x[0],reverse=True);c=hits[0][1]
  if any(x[0]==hits[0][0] and key(x[1]['subject'])!=key(c['subject']) for x in hits):return None
  # Never treat a present-day registry slot as a historical/future claim.
  if re.search(r'\b\d{4}\b',p['query']) and slot in ['capital','currency','language']:return None
  return {**c,'actual_type':c['type'],'entity_match':True,'extraction':'exact entity + typed source field'}
 def rows(self,ids):
  if not ids:return []
  ids=ids[:160];rows=self.db.execute('SELECT rowid,id,title,body,source,license,snapshot,kind FROM passages WHERE rowid IN ('+','.join('?'*len(ids))+')',ids).fetchall();return [dict(zip(['rowid','id','subject','support','source','license','snapshot','kind'],r)) for r in rows]
 def search(self,p):
  q=p['query'];t=target(p);hits=[]
  if t:
   exact=self.titles.get(key(t),[]);names=self.base.get(key(t),set())
   # Prefer the primary unqualified article; a bare ambiguous term cannot select a qualified sense arbitrarily.
   if exact:hits+=self.rows(exact)
   for name in sorted(names):
    qualifier=re.search(r'\(([^)]+)\)$',name)
    if qualifier and terms(qualifier[1])&terms(q):hits+=self.rows(self.titles[key(name)])
  ws=[w for w in key(q).split() if w not in STOP and len(w)>1][:16]
  if ws:
   expr=' OR '.join('"'+w+'"' for w in ws);rows=self.db.execute('SELECT rowid,id,title,body,source,license,snapshot,kind,bm25(passages,0,7,1,0,0,0,0) FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,0,7,1,0,0,0,0) LIMIT 65',(expr,)).fetchall()
   hits += [dict(zip(['rowid','id','subject','support','source','license','snapshot','kind','bm25'],r)) for r in rows]
  uniq={r['id']:r for r in hits}
  def rank(r):
   return (int(t is not None and key(t)==key(re.sub(r'\s*\([^)]*\)$','',r['subject']))),len(terms(r['subject'])&terms(q)),len(terms(r['support'])&terms(q))/max(1,len(terms(q))),-len(r['support']))
  return sorted(uniq.values(),key=rank,reverse=True)
 def candidate(self,p):
  self.audit=[];slot=p['target_slot'];c=self.typed(p)
  if c:return c
  t=target(p)
  if slot=='description' and t:
   defs=self.glossary.get(key(t),[])
   domain=next((d for d in ['physics','chemistry','biology','history'] if re.search(r'\b'+d+r'\b',p['query'],re.I)),None)
   if domain:defs=[r for r in defs if domain in r[2].lower()]
   if defs:
    # Explicit glossary metadata, not a BM25 score or inferred answer type.
    r=defs[0];return {'id':'glossary:'+key(r[0]),'subject':r[0],'value':r[1],'support':r[1],'source':r[2],'license':r[3],'snapshot':r[4],'type':'description','actual_type':'description','attribute':slot,'entity_match':True,'relation':'glossary_definition','extraction':'OpenStax term/meaning XML pair'}
  if slot not in ['description','function','cause','author','composer','artist'] and p['expected_type']!='date':return None
  for r in self.search(p):
   title=r['subject'];base=re.sub(r'\s*\([^)]*\)$','',title);ss=sentences(r['support']);answer=None;actual=None;relation=None;entity=False
   exact=bool(t and key(t)==key(base));qt=terms(p['query']);titleterms=terms(title)
   qualifier=re.search(r'\(([^)]+)\)$',title)
   if exact and qualifier:
    qs={STEM.stem(w) for w in key(p['query']).split()};cs={STEM.stem(w) for w in key(qualifier[1]).split()}
    relation_senses={'author':{'novel','book','poem','play'},'composer':{'music','concerto','symphoni'},'artist':{'paint','art'}}.get(slot,set())
    if not (qs&cs or relation_senses&cs):exact=False
   if slot=='description' and exact:
    # Reject disambiguation pages and contaminated markup rather than repairing it into a claim.
    if re.search(r'may (?:refer to|mean)|can refer to|\{\{|\[\[|ISBN|www\.',r['support']):continue
    lead=next((s for s in ss if re.match(r'^(?:A |An |The )?'+re.escape(base)+r'(?:\s|[,(:])',s,re.I) and re.search(r'\b(?:is|are|was|were|refers to)\b',s)),None)
    if lead:answer=lead;actual='description';relation='explicit_definition';entity=True
   elif slot in ['author','composer','artist'] and exact:
    rx={'author':r'\b(?:written|novel|book|play)\b.{0,55}?\bby\s+([A-Z][a-zA-ZÀ-ž.’\'-]+(?:\s+(?:[A-Z][a-zA-ZÀ-ž.’\'-]+|van|de|von|da)){0,5})','composer':r'\b(?:composed|violin concertos?|music|works?)\b.{0,65}?\bby\s+([A-Z][a-zA-ZÀ-ž.’\'-]+(?:\s+[A-Z][a-zA-ZÀ-ž.’\'-]+){0,4})','artist':r'\b(?:painting|painted)\b.{0,65}?\bby\s+([A-Z][a-zA-ZÀ-ž.’\'-]+(?:\s+(?:[A-Z][a-zA-ZÀ-ž.’\'-]+|van|de|von)){0,4})'}[slot]
    for s in ss:
     m=re.search(rx,s)
     if m and terms(base)<=terms(s):answer=m[1].rstrip('.');actual='person';relation='explicit_agent';entity=True;break
   elif slot=='function' and exact:
    for s in ss:
     if terms(base)<=terms(s) and re.search(r'\b(?:protects?|filters?|monitors?|controls?|manages?|allows?|prevents?|blocks?|stores?|organizes?|organises?|used to|designed to)\b',s,re.I):answer=s;actual='explanation';relation='explicit_function';entity=True;break
   elif slot=='cause':
    # Causal scope, not a paragraph containing "because" somewhere. The question's
    # requested effect/predicate must occur before because/due-to (or after therefore).
    for sentence in ss:
     m=re.search(r'\b(?:because|due to)\b',sentence,re.I)
     effect=sentence[:m.start()] if m else ''
     if not m and self.mode=='normal':
      m=re.search(r'\b(?:therefore|consequently|as a result)\b',sentence,re.I);effect=sentence[m.end():] if m else ''
     ratio=len(qt&terms(effect))/max(1,len(qt))
     threshold=.80 if self.mode=='normal' else .95
     if m and ratio>=threshold:
      # A negative why-predicate needs explicit negative evidence in the effect clause.
      negative=bool(re.search(r'\b(?:not|never|no)\b',p['query'],re.I))
      if negative and not re.search(r"\b(?:not|never|no|cannot|can.t|don.t|doesn.t)\b",effect,re.I):continue
      answer=sentence;actual='explanation';relation='explicit_cause';entity=True;break
   elif p['expected_type']=='date':
    # Date extraction requires entity/title evidence and the requested event in the SAME sentence.
    enough=bool(titleterms and titleterms<=qt)
    if enough:
     for s in ss:
      event=p['needed'].get('event');ys=re.findall(r'\b(\d{3,4})(?:\s*(BC|BCE|AD|CE))?\b',s)
      if len(set(ys))==1 and (not event or re.search(event,s,re.I)) and titleterms<=terms(s) and qt<=terms(s):answer=' '.join(ys[0]).strip();actual='date';relation='explicit_event_date';entity=True;break
   if not answer:
    if len(self.audit)<12:self.audit.append({'id':r['id'],'title':title,'rejection':'no explicit requested relation / entity / answer-type evidence'})
    continue
   c={**r,'id':'passage:'+r['id'],'value':answer,'attribute':slot,'type':actual,'actual_type':actual,'entity_match':entity,'relation':relation,'extraction':'passage/title boost + independent local relation extraction','trusted_match':False}
   if self.verify(p,c)['passed']:return c
  return None
 def verify(self,p,c):
  why=[];slot=p['target_slot'];typ=p['expected_type'];actual=c.get('actual_type',c.get('type'));relation=c.get('relation');val=str(c.get('value',''))
  if not val or len(val)>2200:why.append('empty/oversized span')
  if c.get('attribute')!=slot:why.append('requested slot mismatch')
  if not c.get('entity_match'):why.append('no explicit entity/title match')
  expected={'author':'person','composer':'person','artist':'person','currency':'currency','language':'language','capital':'place','cause':'explanation','function':'explanation','description':'description'}.get(slot,typ)
  if actual!=expected:why.append('independent extracted type mismatch')
  allowed={'description':{'glossary_definition','explicit_definition'},'cause':{'explicit_cause'},'function':{'explicit_function'},'currency':{'typed_field','typed_claim'},'language':{'typed_field','typed_claim'},'capital':{'typed_field','typed_claim'},'author':{'explicit_agent'},'composer':{'explicit_agent'},'artist':{'explicit_agent'}}.get(slot,{'typed_claim','explicit_event_date'})
  if relation not in allowed:why.append('requested relation not explicitly supported')
  if self.mode=='strict' and slot in ['cause','function'] and re.search(r'\b(?:every|all|never|prove|proves|always|guaranteed)\b',p['query'],re.I):why.append('universal/false-premise question not established')
  if c.get('license')not in ['CC-BY-4.0','CC-BY-SA-4.0','CC0-1.0','ODbL-1.0']:why.append('missing/unrecognized source license')
  if not c.get('source') or val not in c.get('support','') and relation not in ['typed_field','typed_claim']:why.append('answer span is not in cited evidence')
  return {'passed':not why,'reasons':why or ['explicit source relation, independent type and entity match'],'mode':self.mode,'slot':slot,'actual_type':actual}
