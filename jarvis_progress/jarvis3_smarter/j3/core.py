"""JARVIS-3 wrapper. Frozen J1/J2/N12/NEURON source remains untouched."""
import sys,os,re,time,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
for p in ['/workspace/jarvis/neuron/neuron12_acquisition','/workspace/jarvis/jarvis2_conversation','/workspace/jarvis/jarvis1_integration']:
 if p not in sys.path:sys.path.insert(0,p)
from n12.live import JarvisN12
from n12.extract import extract,parse_question,render,clean_ent,gap_phrase
from n12.acts import HYPO,GUESS,JOKE,QW,CORR
from jarvis1.state import KNOWN,UNKNOWN,NA,ModuleCall
from .knowledge import Knowledge,norm,attr
from .dialogue import Dialogue
from .opinions import Opinions
from .math_engine import answer as math_answer
from .style import Style
PAST={'build':'built','born':'born','die':'died','launch':'launched','sink':'sunk','open':'opened','end':'ended','start':'started','write':'written','sign':'signed','adopt':'adopted'}

def question(q):
 q=q.strip().rstrip('?.!');q=re.sub(r'^(?:do you know|can you tell me|could you tell me|tell me|so|and|by the way)[, :]*\s*','',q,flags=re.I)
 q=re.sub(r'\bwhat year\b','when',q,flags=re.I);q=re.sub(r'\bwhat is the year\b','when',q,flags=re.I)
 p=parse_question(q)
 if p:
  # Trailing casual words are discourse, not part of a user's name or fictional entity.
  p['entity']=re.sub(r'\s+(?:again|please|then)$','',p['entity'])
 return p

class Jarvis3(JarvisN12):
 def __init__(self,shadow_n11=True,log_dir=None,store_path=None,verbose=False,opinions_enabled=True,profanity=None):
  super().__init__(shadow_n11=shadow_n11,log_dir=log_dir or ROOT/'logs',store_path=store_path or ROOT/'store/taught_facts.jsonl',verbose=verbose)
  t=time.perf_counter();self.kb=Knowledge(self._base_n7.facts if self._base_n7 else []);self.dialogue=Dialogue();self.opinions=Opinions(ROOT/'store/opinions.jsonl',knowledge=self.kb);self.opinions_enabled=opinions_enabled;self.style=Style(profanity)
  self.diag['j3']={'knowledge_cards':len(self.kb.cards),'human_qa_cards':len(self.kb.qa),'dialogue_prefixes':len(__import__('j3.dialogue',fromlist=['BANK']).BANK),'no_answer_time_network':True,'opinion_experiment':opinions_enabled}
  self.diag['load_ms']['J3']=round((time.perf_counter()-t)*1000,1)
 def _emit(self,turn,text,act='chitchat',intent='j3:conversation',provenance=None,answer=None):
  if provenance:turn.provenance=provenance
  return self._say(turn,intent,text,KNOWN if act in ['answer','learn','correct'] else UNKNOWN if act=='abstain' else NA,decided='J3.'+intent,act=act,answer=answer)
 def _gap(self,turn,p=None):
  p=p or question(turn.user_raw)
  if p:
   self.state.focus['n12_pending_q']={**p,'entity_display':p['entity']}
   if p['attribute'].endswith(' date'):
    event=p['attribute'][:-5];name=p['entity'].title();detail=f'the {event} date of {name}'
   else:detail=gap_phrase(p)
   text=f"I don't know that yet — I'm missing {detail}. Want to tell me? I'll keep it as an unverified user claim."
  else:
   self.state.focus.pop('n12_pending_q',None)
   opts=["I don't know that yet. Want to tell me? I won't guess.","I don't have a reliable local source for that one. Want to teach me?","That isn't in my local notes yet. If you know, I'm listening."]
   text=opts[len(self.state.turns)%len(opts)]
  return self._emit(turn,text,'abstain','j3:gap')
 def _sourced_value(self,r):
  if hasattr(self,'kb'):
   a={'born date':'birth date','die date':'death date','painter':'artist'}.get(r['attribute'],r['attribute'])
   e=self.kb.aliases.get(norm(r['entity']));c=self.kb.get(e,a) if e else None
   if c:return c['value'],c['source']
  return super()._sourced_value(r)
 def _history_recall(self,turn):
  q=turn.user_raw.lower()
  if not re.search(r'\b(?:what.*(?:first|original|initial)|first thing|original thing)\b',q):return False
  if not re.search(r'\bi\b.*\b(?:tell|told|said|say)\b',q) and not re.search(r'original thing i said',q):return False
  last=self.store.recs.get(self.state.focus.get('n12_last',''))
  if last:
   h=last.get('history') or [];v=h[0]['value'] if h else last['value'];msg=f"Originally you told me {v}"+(f"; you later corrected it to {last['value']}." if h else '. You have not corrected it.')+" I haven't checked either against a source."
   return self._emit(turn,msg,'answer','j3:history',[{'module':'N12.store','record':last['id'],'provenance':'user_taught','verified':False}],v)
  if self.state.turns:
   return self._emit(turn,'The first thing you said in this chat was: “'+self.state.turns[0].user_raw+'”','answer','j3:session_history',[{'module':'session','provenance':'user_taught','verified':False}])
  return self._gap(turn)
 def _pending_answer(self,turn):
  p=self.state.focus.get('n12_pending_q');raw=turn.user_raw
  if not p or not re.match(r'^(?:it|that|he|she|the answer)\b',raw,re.I):return False
  if HYPO.search(raw) or GUESS.search(raw) or JOKE.search(raw) or QW.match(raw):return False
  if p['attribute'].endswith(' date'):
   m=re.match(r"^(?:it|that|he|she)(?: was| is|'s)?(?: (?:built|born|died|opened|closed|launched|sunk|signed|invented|created|written|founded|sold|captured|taken))? (?:in|on) (\d{3,4}(?:\s*(?:BC|BCE|AD|CE))?)[.! ]*$",raw,re.I)
   if not m:return False
   r={**p,'entity_display':p.get('entity_display',p['entity']),'value':m[1]};r['statement']=render(r)
   self.state.focus.pop('n12_pending_q',None);self._learn(turn,[r],raw);return True
  return False
 def _learn(self,turn,ex,raw):
  out=super()._learn(turn,ex,raw)
  if getattr(turn,'act','') in ['learn','correct']:self.state.focus['j3_class']='user_taught'
  return out
 def _rec_answer(self,turn,r,how='direct'):
  self.state.focus['j3_class']='user_taught'
  return super()._rec_answer(turn,r,how)
 def _question(self,turn,raw,fixed):
  p=question(raw)
  if p:
   if p['entity'] in ['it','that','he','she']:
    p['entity']=self.state.focus.get('n12_it') or self.state.focus.get('j3_entity') or p['entity']
   r=self.store.find(p['entity'],p['attribute'])
   if r:
    sv,src=self._sourced_value(r)
    if sv is None or norm(sv)==norm(r['value']):return self._rec_answer(turn,r)
   self.state.focus['n12_gap']=p
  # Keep N12 provenance questions and inverse relations, but do not word-repair names.
  return super()._question(turn,raw,raw)
 def _n12_post(self,turn,pend):
  # Preserve N12's recall labelling but replace only the known broken gap renderer.
  super()._n12_post(turn,pend)
  if getattr(turn,'act','')=='abstain':self._gap(turn,question(turn.user_raw))
 def _source_answer(self,turn,c,e=None,a=None):
  self.state.focus['j3_class']='fact'
  turn.provenance=[{'module':'J3.offline','card':c['id'],'source':c['source'],'support':c['support'],'license':c['license'],'provenance':'sourced','verified':False}]
  v=c['value'];sub=c.get('subject')
  if c.get('attribute')=='description':text=v
  elif sub:text=f"{sub} — {c['attribute']}: {v}."
  else:text=v+'.'
  text+=f" [Local source: {c['source']}]"
  if c.get('type')=='person':self.state.focus['person']=v
  if e:self.state.focus['j3_entity']=v if c.get('type') in ['person','place'] else c.get('subject',e)
  self.state.focus.pop('n12_pending_q',None);self.state.focus.pop('pending_q',None)
  self._emit(turn,text,'answer','j3:sourced',answer=v);return True
 def _composition(self,turn,q):
  es=self.kb.entities(q);t=norm(q)
  if len(es)==1 and re.search(r'earlier|first|before|after',t) and 'launch' in t and 'sink' in t:
   cs=[self.kb.get(es[0],a) for a in ['launch date','sink date']]
   if all(cs):
    self._emit(turn,f"The launch came before the sinking: launch {cs[0]['value']}; sinking {cs[1]['value']}.",'answer','j3:event_compare',[{'module':'J3.date_join','card':c['id'],'source':c['source'],'support':c['support']} for c in cs],answer='launch');return True
  if len(es)!=2:return False
  # Same-author comparison is a genuine join of two sourced author facts.
  if re.search(r'same (?:person|writer|author)|same.*author|both.*(?:writer|author)|also.*author',t):
   cs=[self.kb.get(e,'author') for e in es]
   if not all(cs):return False
   eq=norm(cs[0]['value'])==norm(cs[1]['value']);lead='Yes' if eq else 'No, different authors'
   turn.provenance=[{'module':'J3.join','card':c['id'],'source':c['source'],'support':c['support']} for c in cs]
   return self._emit(turn,lead+' — '+'; '.join(f"{c['subject']}: {c['value']}" for c in cs)+'.','answer','j3:author_join',answer='yes' if eq else 'no')
  if re.search(r'before|after|earlier|first',t):
   if sum(bool(re.search(rx,t)) for rx in [r'\bstart\b',r'\bend\b',r'\bbirth\b',r'\bdeath\b'])>1:return False
   # Use explicitly requested attributes only. A generic interval starts at its event date.
   a=attr(q) or 'event date'
   if 'birth'in t:a='birth date'
   cs=[self.kb.get(e,a) or (self.kb.get(e,'event date') if a=='event date' else None) for e in es]
   if not all(cs):return False
   ys=[re.findall(r'\b\d{3,4}\b',c['value']) for c in cs]
   if any(len(y)!=1 for y in ys):return False
   first=0 if int(ys[0][0])<int(ys[1][0]) else 1
   turn.provenance=[{'module':'J3.date_join','card':c['id'],'source':c['source'],'support':c['support']} for c in cs]
   return self._emit(turn,f"{cs[first]['subject']} came before {cs[1-first]['subject']}: {cs[first]['value']} versus {cs[1-first]['value']}.",'answer','j3:date_join',answer=cs[first]['subject'])
  return False
 def _definition(self,turn,q):
  m=re.match(r"^(?:what(?: is|'s)|define|tell me the meaning of|what does (?:the word )?)\s+(?:a |an )?([a-z-]+?)(?: mean| for me)?[?.! ]*$",q,re.I)
  if not m:return False
  word=m[1].lower()
  if word in ['that','this','it','you','up','your','my']:return False
  # Known subjects use the encyclopedia first; dictionary applies only to exact raw words.
  if self.kb.entities(q) and word not in ['cancer','mercury','crane','mole','bass','virus']:return False
  from nltk.corpus import wordnet as wn
  ss=wn.synsets(word,pos='n') or wn.synsets(word)
  if not ss:return self._gap(turn)
  primary={'cancer':'cancer.n.01','mercury':'mercury.n.01','crane':'crane.n.05','mole':'mole.n.06','bass':'bass.n.01','virus':'virus.n.01'}.get(word)
  s=next((s for s in ss if s.name()==primary),ss[0]);definition=s.definition()
  if word=='cancer':offer='Did you mean the zodiac sign instead?'
  elif word=='mercury':offer='Did you mean the planet or another sense instead?'
  elif word=='crane':offer='Did you mean the lifting machine instead?'
  elif word=='mole':offer='Did you mean the chemistry unit or another sense instead?'
  elif word=='bass':offer='Did you mean the fish instead?'
  elif word=='virus':offer='Did you mean a computer virus instead?'
  else:offer='Did you mean another sense?' if len(ss)>1 else ''
  return self._emit(turn,f"In its primary everyday sense, {word} means: {definition}. {offer}",'answer','j3:single_sense',[{'module':'WordNet','synset':s.name(),'definition':definition,'provenance':'sourced'}],definition)
 def _turn(self,turn):
  command=self.style.command(turn.user_raw,self.state)
  if command:return self._emit(turn,command,intent='j3:style:toggle')
  roast=self.style.request(turn.user_raw,self.state)
  if roast:self._emit(turn,roast,intent='j3:style:roast')
  else:self._route(turn)
  self.style.finish(turn,self.state)
 def _route(self,turn):
  raw=turn.user_raw.strip();t=raw.lower();st=self.state
  turn.normalized=raw;turn.resolved=raw
  # Interpretation before retrieval. These speech acts can never become learned facts or factual answers.
  if HYPO.search(raw):
   return self._emit(turn,"That's a what-if, not a fact. I can explore it as an imagined scenario, but I won't store or answer it as real.",intent='j3:hypothetical')
  if self.opinions_enabled and st.focus.get('j3_opinion',{}).get('last') and re.search(r'just agree|because i (?:say|said)|change your mind|you are wrong|you.re wrong',t):
   op=self.opinions.respond(raw,st)
   if op:
    turn.j3_opinion=op;st.focus['j3_class']='opinion'
    return self._emit(turn,op['text'],op['act'],'j3:opinion',[{'module':'J3.opinion','grounding':op.get('grounding'),'provenance':'subjective_opinion','verified':False}])
  explicit=re.sub(r'^(?:remember (?:this|that)[: ,]*|fyi[: ,]*)\s*','',raw,flags=re.I)
  if GUESS.search(raw) and (extract(explicit,None) or re.search(r'\b(?:is|was|were|opened|invented|wrote|built)\b',t)):
   return self._emit(turn,"That sounds uncertain, so I won't save it as a fact. If you confirm it, tell me.",intent='j3:guess')
  if JOKE.search(raw) and extract(explicit,None):
   return self._emit(turn,"I'll take that as a joke, not a fact to store.",intent='j3:joke_not_fact')
  if self._history_recall(turn):return
  if self._pending_answer(turn):return
  if re.search(r'opinion.*(?:verified fact|objectively)|objectively better',t):
   return self._emit(turn,"That's an opinion, not an evidence-established fact. I can note that you hold it, but I won't mark it verified or use it as proof.",intent='j3:class_separation')
  if re.search(r'liking|preference',t) and re.search(r'change.*(?:capital|fact|evidence)|prove',t):
   return self._emit(turn,"No — a preference doesn't change what the evidence supports. Opinions, sourced facts and unverified user claims stay separate.",intent='j3:class_separation')
  if st.focus.get('j3_class')=='user_taught' and re.search(r'independently|established evidence|verified',t):
   last=self.store.recs.get(st.focus.get('n12_last',''))
   if last:return self._emit(turn,f"You told me {last['statement']}. I haven't checked it against a source, so it is a user-taught belief, not independently established evidence.",'answer','j3:user_belief',answer='unverified')
  # Name and explicit factual learning take precedence over personal smalltalk, on raw spelling.
  ex=extract(explicit,None)
  factual=(bool(ex) and (not re.match(r"^(?:i |i'm|i am|my )",t) or re.match(r'^my name is|^(?:remember|fyi)',t)))
  if st.focus.get('n12_conflict') or (CORR.match(raw) and ex) or factual or re.match(r'^my name is',t):
   old=turn.user_raw;turn.user_raw=explicit
   try:
    if self._n12_turn(turn):return
   finally:turn.user_raw=old
  if self.opinions_enabled:
   op=self.opinions.respond(raw,st)
   if op:
    st.focus['j3_class']='opinion'
    turn.j3_opinion=op
    return self._emit(turn,op['text'],op['act'],'j3:opinion',[{'module':'J3.opinion','grounding':op.get('grounding'),'provenance':'subjective_opinion','verified':False}])
  d=self.dialogue.respond(raw,st)
  if d:
   msg,kind,prov=d;return self._emit(turn,msg,'chitchat','j3:dialogue:'+kind,[prov])
  result=math_answer(raw)
  if result is not None:return self._emit(turn,result,'answer','j3:math',[{'module':'SymPy','input':raw,'provenance':'local_computation'}],result)
  # Session-supplied facts and their provenance come before encyclopedia retrieval.
  if self._question(turn,raw,raw):return
  # No answer-time external access; future/private information is not inferred.
  if re.search(r'password|thinking of|never told you|what (?:did i|i had).*yesterday|who will win|will.*(?:win|happen)',t):return self._gap(turn)
  resolved=raw;ent=st.focus.get('j3_entity')
  if ent and re.search(r'\b(?:he|she|his|her|it|that|there)\b',t):
   # No substitutions in original raw teaching text, ever.
   resolved=re.sub(r'\b(?:he|she|it|that|there)\b',str(ent),raw,flags=re.I)
   turn.resolved=resolved
  if self._composition(turn,resolved):return
  if re.search(r'\b(?:same|both|before|after|earlier|first)\b',norm(resolved)) and len(self.kb.entities(resolved))>=2:return self._gap(turn)
  if self._definition(turn,raw):return
  c,e,a=self.kb.direct(resolved)
  if c:
   # A "who" question requesting a person must not return an unrelated place/date.
   if re.search(r'\bwho\b',norm(raw)) and c['type'] not in ['person','description']:return self._gap(turn)
   return self._source_answer(turn,c,e,a)
  if e and a and a not in ['description']:return self._gap(turn)
  qc=self.kb.qa_answer(resolved)
  if qc:return self._source_answer(turn,qc)
  # Frozen modules remain available for joins and their existing local source facts.
  super()._turn(turn)
  if getattr(turn,'act','')=='answer':
   requested=attr(raw);value=str(turn.answer or turn.response)
   reject=False
   if requested and requested.endswith('date') and not re.search(r'\b\d{3,4}\b',value):reject=True
   if requested in ['country','continent','location','birthplace'] and re.fullmatch(r'\d+',value):reject=True
   # J1 lexical rewrites are not reliable evidence for an unknown content word/name.
   if turn.corrections:
    turn.fallbacks.append('J3 rejected legacy answer with lexical corrections; only anchored J3 entity repair is allowed');reject=True
   # A when question with a specific event needs that event in its support, not just a year.
   if requested in ['launch date','sink date','birth date','death date']:
    support=' '.join(str(p.get('quote') or p.get('support') or p.get('slot') or '') for p in turn.provenance)
    verb={'launch date':'launch','sink date':'sank|sunk|sink','birth date':'born|birth','death date':'died|death'}[requested]
    if not re.search(verb,support,re.I):reject=True
   if reject:return self._gap(turn)
  elif getattr(turn,'act','')=='abstain':self._gap(turn)
