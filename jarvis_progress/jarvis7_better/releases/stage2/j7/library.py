"""Strict source-field/glossary subset. A matching BM25 score is NEVER proof."""
import re,sys,json,datetime
from pathlib import Path
sys.path.insert(0,'/workspace/jarvis/jarvis4_world/library_hookup')
from hook.retrieval import PassageLibrary,key
class StrictLibrary:
 def __init__(self):self.base=PassageLibrary('strict')
 def request(self,q):
  z=q.lower().strip(' ?!.');z=re.sub(r'^(?:can you tell me|could you tell me|please tell me|tell me)\s+','',z)
  slots=[s for s,rx in [('currency',r'\bcurrenc(?:y|ies)\b'),('language',r'\blanguage\b'),('capital',r'\bcapital(?: city)?\b')]if re.search(rx,z)]
  if slots:return {'slot':slots[0],'mixed':len(slots)>1,'query':q,'definition':False}
  m=re.match(r'^(?:what is|what are|define)\s+(?:a |an |the )?(.+)$',z)
  if not m:return None
  term=re.sub(r'\s+(?:for me|please)$','',m[1]);domain=None
  dm=re.search(r'\s+in (biology|chemistry|physics|computing|river geography|grammar)$',term)
  if dm:domain=dm[1];term=term[:dm.start()]
  if term in ['cancer','mercury','virus','computer virus','crane','bass']:return None
  # Question head must be a whole concept, not a relation with an embedded predicate.
  if re.search(r'\b(?:of|that|which|responsible|needed|when|where|who|my|your)\b',term):return None
  return {'slot':'description','query':q,'term':term,'domain':domain,'definition':True,'mixed':False}
 def candidate(self,r):
  q=r['query'];slot=r['slot'];self.audit=[]
  def reject(why):self.audit.append(why);return None
  if r['mixed']:return reject('multiple requested slots require a structured multi-answer, not one guessed slot')
  if re.search(r'nonexistent|fictional|invented|imaginary|made.up|password|secret|guaranteed|\bwill\b|\b(?:every|always|all)\b',q,re.I):return reject('unsupported/private/future/universal premise')
  if slot in ['capital','currency','language']:
   if re.search(r'\b\d{3,4}\b|historical|formerly|previous|used to',q,re.I):return reject('present registry cannot establish a dated claim')
   p={'query':q,'target_slot':slot};c=self.base.typed(p)
   if not c:return reject('no unique exact entity and independently typed source field')
   entities={key(x['subject'])for x in self.base.cards if any(' '+key(a)+' 'in ' '+key(q)+' ' for a in x['aliases'] if len(key(a))>2)}
   if len(entities)>1:return reject('more than one source entity in question')
   expected={'capital':'place','currency':'currency','language':'language'}[slot]
   if c.get('actual_type')!=expected or c.get('attribute')!=slot:return reject('source type or slot mismatch')
   if c.get('relation')not in ['typed_field','typed_claim']:return reject('unrecognized field provenance')
   if not c.get('source') or not c.get('support') or not c.get('value'):return reject('source lacks proof field')
   return c
  term=r['term'];defs=self.base.glossary.get(key(term),[])
  domain=r.get('domain')
  if domain:defs=[x for x in defs if domain in x[2].lower()]
  if not domain and term in ['mole','cell','culture','work','power','charge','solution','bond','field']:return reject('ambiguous sense; specify a discipline')
  candidates=[]
  for row in defs:
   name,value,source,lic,snapshot,module=row
   if key(name)!=key(term) or lic!='CC-BY-4.0' or not source or not module:continue
   body=value.split(' — ',1)[-1];words=re.findall(r"[a-zA-Z]+(?:'[a-z]+)?",body)
   # Explicit term/meaning XML, explanatory prose, no bare algebra/notation.
   if len(words)<6 or len(words)>65:continue
   if re.search(r'\b(?:Z|N)\b|[{}\\]|represented by|common for|also responsible|can be thought of as',body):continue
   if re.search(r'\b(?:same|different)\b.*\b(?:Z|N)\b',body):continue
   candidates.append(row)
  if not candidates:return reject('no sufficiently explicit prose glossary definition; free-form passage guesses disabled')
  # Prefer fuller plain-language source definitions, deterministically. Never manufacture a type from the question.
  row=max(candidates,key=lambda x:(len(re.findall(r'[a-zA-Z]+',x[1])),x[2]));name,value,source,lic,snapshot,module=row
  return {'id':'j7-glossary:'+key(name),'subject':name,'value':value,'support':value,'source':source,'license':lic,'snapshot':snapshot,'attribute':'description','actual_type':'description','type':'description','relation':'glossary_definition','entity_match':True,'extraction':'exact XML term/meaning pair; natural-language completeness filter'}
 def verify(self,r,c):
  typ={'capital':'place','currency':'currency','language':'language','description':'description'}[r['slot']]
  p={'query':r['query'],'target_slot':r['slot'],'expected_type':typ}
  v=self.base.verify(p,c)
  if r['definition'] and key(c['subject'])!=key(r['term']):v={'passed':False,'reasons':['exact concept mismatch']}
  return v
