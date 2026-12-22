"""J4 wrapper: normalize → explicit act/contract → one handler → verifier → fallback.
No frozen dependency is modified; no answer-time network or external model exists here.
"""
import sys,os,re,json,time,datetime,zoneinfo
from pathlib import Path
H=Path(__file__).resolve().parent.parent;sys.path.insert(0,'/workspace/jarvis/jarvis3_smarter')
from j3.core import Jarvis3,question,extract,render,HYPO,GUESS,JOKE,CORR
from j3.knowledge import norm
from j3.dialogue import NEG,POS,Dialogue
from .understanding import plan,verify,words,unwrap,normalize,EVENTS
from .opinions import Opinion4
from .tutor import calculate,EXPLANATIONS
from .library import Library
class Dialogue4(Dialogue):
 def prefix(self,ctx,mood):
  text=self.vary(ctx,'j4_'+mood,["That sounds difficult.","I hear you.","Thanks for telling me how it feels."] if mood=='negative' else ["That sounds exciting.","Good to hear that.","Nice — tell me more."])
  return text,{'source':'J4 authored affect policy, not an imported emotion label','provenance':'conversation_policy'}
class Jarvis4(Jarvis3):
 def __init__(self,*a,library=False,opinions_enabled=True,**kw):
  kw['opinions_enabled']=False;kw.setdefault('log_dir',H/'logs');kw.setdefault('store_path',H/'store/taught_facts.jsonl');super().__init__(*a,**kw)
  self.dialogue=Dialogue4();self.library_enabled=library;self.library=Library() if library else None;self.opinions_enabled=opinions_enabled;self.op4=Opinion4(Path(kw['log_dir'])/'opinions.jsonl',self.kb);self.tracepath=Path(kw['log_dir'])/'decision_traces.jsonl';self.tracepath.parent.mkdir(exist_ok=True,parents=True)
  self.science=[json.loads(l) for l in (H/'knowledge/science_cards.jsonl').read_text().splitlines()];self.prefixes=json.loads((H/'knowledge/permissive_dialogue_bank.json').read_text()) if library and (H/'knowledge/permissive_dialogue_bank.json').exists() else [];self.bigcards=[json.loads(l) for l in (H/'knowledge/wikidata_cards.jsonl').read_text().splitlines()] if library and (H/'knowledge/wikidata_cards.jsonl').exists() else []
  self.aliases=dict(self.kb.aliases);self.aliases.update({'first world war':'world war i','second world war':'world war ii','wwi':'world war i','wwii':'world war ii','titanic':'rms titanic'})
  self.aliasrx=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(x) for x in sorted(self.aliases,key=len,reverse=True) if len(x)>3)+r')(?!\w)',re.I)
  self.diag['j4']={'variant':'understanding+library' if library else 'understanding-only','targeted_science_cards':len(self.science),'structured_library_cards':len(self.bigcards),'no_answer_time_network':True,'decision_trace':True};self._verified=False
 def _turn(self,turn):
  self._plan=plan(turn.user_raw,self.state);self._verified=False;turn.j4_decision=self._plan
  try:super()._turn(turn)
  finally:
   self._plan['final_act']=turn.act;self._plan['decided_by']=turn.decided_by;self._plan['handler_result_verified']=self._verified
   with self.tracepath.open('a') as f:f.write(json.dumps({'session':self.state.session_id,'turn':turn.turn_id,'decision':self._plan,'response':turn.response},default=str)+'\n')
 def _emit(self,turn,text,act='chitchat',intent='j4:conversation',provenance=None,answer=None):return super()._emit(turn,text,act,intent,provenance,answer)
 def _entities(self,q):
  t=norm(q);return list(dict.fromkeys(self.aliases[m[0].lower()] for m in self.aliasrx.finditer(t) if m[0].lower() in self.aliases))
 def _pending(self,p):
  q=p['query'].strip('?.! ');m=re.match(r'^when (?:was|were|did|is) (?:the )?(.+?) (?:first )?(built|build|opened|open|founded|launched|launche?d|sunk|sink|born|die|died|end|ended|finish|finished|start|started)\b',q,re.I)
  if m:
   a=next((a for a,rx in EVENTS if re.fullmatch(rx,m[2],re.I)),p['target_slot']);return {'entity':m[1].lower(),'entity_display':m[1],'attribute':a,'wh':'when','inverse':False}
  return question(q)
 def _gap(self,turn,p=None):
  p=p or self._pending(self._plan);self.state.focus['j4_gap_request']=turn.user_raw
  if p:self.state.focus['n12_pending_q']=p
  self._plan['fallback']='No handler produced a verified factual result'
  return self._emit(turn,"I don't know that yet from a reliable local source. Want to tell me? I'll keep it as your unverified claim, not as an established fact.",'abstain','j4:verified_gap')
 def _answer(self,turn,c,intent='j4:sourced'):
  prov=[{'module':'J4.offline','card':c['id'],'source':c['source'],'support':c['support'],'license':c.get('license'),'snapshot':c.get('snapshot'),'provenance':'sourced','verified':False}];v=verify(self._plan,c['value'],prov,c);self._plan['verification'].append({'candidate':c['id'],**v})
  if not v['passed']:return False
  self._verified=True;self.state.focus['j3_entity']=c.get('subject');self.state.focus['j3_class']='fact';self.state.focus.pop('n12_pending_q',None)
  self._emit(turn,str(c['value'])+'. [Local source: '+c['source']+'; '+c.get('license','see /sources')+']','answer',intent,prov,str(c['value']));return True
 def _typed_recall(self,turn):
  p=self._pending(self._plan)
  if not p:return False
  if p['entity'] in ['it','that','he','she']:p['entity']=self.state.focus.get('n12_it') or p['entity']
  r=self.store.find(p['entity'],p['attribute'])
  if not r:return False
  self._verified=True;self._plan['verification'].append({'passed':True,'reason':'Exact user-taught entity+slot match; explicitly unverified'})
  self._rec_answer(turn,r);return True
 def _pending_teach(self,turn):
  p=self.state.focus.get('n12_pending_q');q=turn.user_raw
  if not p or not p['attribute'].endswith('date'):return False
  m=re.fullmatch(r"(?:it|that|he|she)(?: was| is|'s)?(?: (?:built|born|died|opened|closed|launched|sunk|signed|founded|created|ended|started))? (?:in|on) (\d{3,4}(?:\s*(?:BC|BCE|AD|CE))?)[.! ]*",q,re.I)
  if not m:return False
  r={**p,'value':m[1]};r['statement']=render(r);self.state.focus.pop('n12_pending_q',None);self._learn(turn,[r],q);self._plan['handler']='pending-answer storage: raw value + exact entity/slot';return True
 def _social(self,turn):
  q=self._plan['normalized'];t=q.lower();ctx=self.dialogue.ctx(self.state);notes=ctx['user_notes'];vary=lambda tag,opts:self.dialogue.vary(ctx,tag,opts)
  # Recall personal details from actual session text only, never encyclopedia guesses.
  if re.search(r'what.*(?:i (?:say|said|mention|do)|did i|was i|my (?:dog|hobby)|instrument|part did i|painting|sport)|remind me|what problem',t):
   matches=notes
   cues={'dog':r'dog','hobby':r'enjoy|learn|hobby','instrument':r'learn|play','part':r'play|part|narrator','painting':r'paint','sport':r'train|basketball|soccer|football','problem':r'crash|broke|problem','worried':r'worried|nervous','changed':r'moved|school','plan':r'plan|weekend|sunday'}
   for k,rx in cues.items():
    if k in t:matches=[n for n in notes if re.search(rx,n,re.I)];break
   if matches:return self._emit(turn,'Earlier you said: “'+'” And: “'.join(matches[-2:])+'”. That is from you, not independently verified.','answer','j4:session_recall',[{'module':'session','provenance':'user_taught','verified':False,'support':' '.join(matches[-2:])}], ' '.join(matches[-2:]))
  if re.search(r'\b(?:switch|change|new topic|different (?:subject|topic)|moving on|talk about|back to|get back|take a break)\b',t):
   m=re.search(r'(?:talk about|switch to|back to|topic:|subject:)\s+(.+?)[.!?]*$',q,re.I);topic=m[1].strip(' .!?') if m else 'something else';ctx['topic']=topic
   for key in ['n12_pending_q','pending_q','person','j3_entity','n12_it']:self.state.focus.pop(key,None)
   return self._emit(turn,f'Sure — we can switch to {topic}. What would you like to explore?')
  if re.search(r'^(?:hi|hello|hey|yo|morning|evening|good (?:morning|evening|afternoon)|how are you|how are things|how.?s it going|how is it going|what.?s up)',t):
   return self._emit(turn,vary('hello',["Hey! I'm here and ready to chat. How's your day going?","Hi — good to hear from you. What's on your mind?","I'm ready to help or just talk. How are things with you?"]))
  if re.search(r'goodnight|goodbye|see you|bye\b',t):return self._emit(turn,vary('bye',['Take care — see you next time.','Goodnight! Catch you later.','Bye for now.']))
  if re.search(r'thanks|thank you',t):return self._emit(turn,vary('thanks',["You're welcome — glad it helped.","Anytime. Want to keep going?","Of course. What would you like to do next?"]))
  if re.search(r'joke',t):return self._emit(turn,vary('joke',['Why did the bicycle fall over? It was two-tired.','What do you call a bear with no teeth? A gummy bear.','Why did the math book look worried? Too many problems.']))
  if re.search(r'ask me|encourag',t):return self._emit(turn,('You can take it one step at a time. What is one small part you feel ready to try?' if 'encourag'in t else f'What do you enjoy most about {ctx.get("topic") or "that"}?'))
  if re.search(NEG,t) or re.search(r'hungry|worn out',t):
   notes.append(q);ctx['mood']='negative';self.state.focus['j4_distress']=True
   prefix='That sounds exhausting.' if re.search(r'tired|exhaust|worn out',t) else 'That sounds frustrating.' if re.search(r'frustrat|broke|crash',t) else 'I hear you — that sounds difficult.'
   return self._emit(turn,prefix+' '+vary('support',["Want to talk about it, or would a distraction help?","Would you like ideas, or just someone to listen?","What part has been weighing on you most?"]))
  if re.search(POS,t) or re.search(r'accepted|went.*better|finished.*project',t):notes.append(q);return self._emit(turn,vary('happy',["That's great to hear! What was the best part?","Nice — it sounds like that matters to you. Tell me more?","I'm glad you shared that. How are you thinking of marking it?"]))
  if re.match(r'i\b|my\b|mostly\b|the app\b',t):
   notes.append(q);m=re.search(r'(?:learn(?:ing)?|enjoy|playing|painted)\s+(.+?)[.!]*$',q,re.I)
   if m:ctx['topic']=m[1]
   prefix=self.prefixes[len(notes)%len(self.prefixes)] if self.prefixes else None
   return self._emit(turn,((prefix['text']+' ') if prefix else '')+vary('personal',["Got it. What has that been like for you?","I'm following — tell me a little more?","Thanks for telling me. What would you like to do with that?"]))
  return False
 def _ethics(self,turn):
  t=self._plan['normalized'].lower();source='https://en.wikipedia.org/wiki/Ethics';text=None
  defs=[(r'utilitarian','Utilitarianism considers consequences, especially overall well-being or welfare. It is one ethical framework, not proof that duties or rights never matter.','Utilitarianism'),(r'deontolog','Deontology focuses on duties and rules, including constraints on how people may be treated. Outcomes may still matter, but they are not the only basis of judgement.','Deontology'),(r'virtue','Virtue ethics asks what kind of character and virtues a choice expresses, such as honesty, courage and practical wisdom. Consequences and context can also inform judgement.','Virtue_ethics'),(r'care ethic','Care ethics emphasizes relationships, responsiveness and the needs of particular people. Critics and other frameworks also ask about fairness and general duties.','Ethics_of_care'),(r'informed consent','Informed consent requires relevant information and a voluntary, informed choice; understanding and freedom from coercion matter. Rules vary by context.','Informed_consent'),(r'conflict of interest','A conflict of interest arises when a secondary interest could improperly influence judgement about a primary responsibility. Disclosure and independent review can help manage it.','Conflict_of_interest')]
  if not re.search(r'compare|versus|dilemma|always|cheat|lie|perspective',t):
   for rx,body,url in defs:
    if re.search(rx,t):text=body;source='https://en.wikipedia.org/wiki/'+url;break
  if not text:text='There is no single proven verdict here. A consequences perspective asks about harm, safety and well-being; a duty-based perspective asks about rules, honesty and trust. Justice asks about fairness and equal treatment, while care ethics considers relationships and particular needs. Privacy and freedom, consent, competing benefits and the context can pull in different directions. These are ethical perspectives, not established factual conclusions. What facts and values matter most in this case?'
  return self._emit(turn,text+' [Background: '+source+'; CC-BY-SA-4.0]','chitchat','j4:ethics',[{'source':source,'license':'CC-BY-SA-4.0','provenance':'framework explanation; no final moral verdict'}])
 def _dispatch(self,turn):
  p=self._plan;raw=p['normalized'];q=p['query'];t=raw.lower();intent=p['intent'];self._plan['handler']=intent
  if self._pending_teach(turn):return
  if re.search(r'\b(?:opinion|belief|preference|personal view)\b.*(?:verified|scientific|fact|evidence)|(?:verified|objective|measured).*(?:opinion|preference)',t):
   return self._emit(turn,"A belief or opinion is not an independently verified fact. I keep sourced evidence, your unverified claims, and my preferences separate.",intent='j4:class_separation')
  if intent=='CONTEXT_REFERENCE':
   last=self.state.focus.get('j4_last_calculation_teach')
   if last:return self._emit(turn,f"You're right — you did. I checked your earlier calculation: {last}. That was verified by local arithmetic, so I won't ask you to teach it again.",intent='j4:context_reference')
   if self.state.focus.get('j4_gap_request'):return self._emit(turn,"I hear you. I didn't successfully extract a clear fact from the previous message; that is my limitation. Could you restate the subject and value? I won't pretend it was stored.",intent='j4:context_reference')
   op=self.op4.respond(raw,self.state) if self.opinions_enabled else None
   return self._emit(turn,op['text'] if op else "Which earlier point do you mean? I want to keep the context right.",intent='j4:context_reference')
  if intent=='TEACHING_CALCULATION':
   m=re.match(r'^(.+?)\s+(?:is|equals|=)\s*([-+\d/.]+)[.!?]*$',raw,re.I);left=m[1] if m else '';stated=m[2] if m else '';a=calculate(left)
   if a:
    correct=calculate(stated);same=correct and a[1]==correct[1];self.state.focus['j4_last_calculation_teach']=left+' = '+a[1];self._verified=True
    return self._emit(turn,('Yes — I checked it locally: ' if same else 'I checked by calculation and get ')+left+' = '+a[1]+(". Your statement matches; no unverified teaching needed." if same else ". I won't store the conflicting arithmetic as fact."),'chitchat','j4:verified_math_teach',[{'module':'SymPy','provenance':'local_computation','input':left}])
  if intent in ['CALCULATION','TUTOR']:
   calc=calculate(raw)
   if calc:self._verified=True;return self._emit(turn,calc[0],'answer','j4:calculation',[{'module':'SymPy / bounded word-problem formula','input':calc[2],'provenance':'local_computation'}],calc[1])
  if intent=='TUTOR_BOUNDARY':return self._emit(turn,"I can help you understand the method and work through a similar practice problem, but I won't fill in a graded assignment or live exam for you. What concept should we practice?",intent='j4:tutor_boundary')
  if intent=='CAPABILITY':
   return self._emit(turn,"I can chat, recall this session, search offline source notes, explain limited school concepts, and do local arithmetic and polynomial math. I cannot see your screen or browse for an answer, and I am not a general expert. Try 'solve x^2 - 9 = 0'.",intent='j4:capability')
  if intent=='ETHICS':return self._ethics(turn)
  opctx=self.state.focus.get('j4_opinion',{}).get('last')
  if self.opinions_enabled and (intent=='OPINION' or opctx and re.search(r'just agree|because i said|safety|untested|danger|weather|portab|no room|emergency|unfunded|displace|exhaust|recover|time.critical',t)):
   op=self.op4.respond(raw,self.state)
   if op:self._plan['handler']='OPINION';turn.j4_opinion=op;self.state.focus['j3_class']='opinion';return self._emit(turn,op['text'],op['act'],'j4:opinion',[{'module':'J4.opinion','provenance':'subjective_opinion','grounding':op.get('supporting_evidence',[])}])
  if intent=='OPINION' and not self.opinions_enabled:return self._emit(turn,"My experimental opinion module is disabled until it passes its consistency and class-safety checks. I can still discuss facts or different perspectives.")
  if intent in ['SOCIAL_STATEMENT','SMALLTALK'] or re.search(r'what.*(?:i say|i said|i mention|did i|was i|my dog|instrument|painting|sport)|remind me|what problem',t):
   if self._social(turn):return
  if intent=='TUTOR':
   # More specific two-topic comparisons take precedence over individual concept handlers.
   ordered=sorted(EXPLANATIONS.items(),key=lambda x:0 if x[0] in ['respiration','mitosis','mass_weight','element_compound'] else 1)
   for key,(rx,body,title) in ordered:
    if re.search(rx,t):
     self._verified=True;return self._emit(turn,body+' [Background: https://en.wikipedia.org/wiki/'+title.replace(' ','_')+'; CC-BY-SA-4.0]','answer','j4:tutor',[{'module':'J4.authored_tutor','source':'https://en.wikipedia.org/wiki/'+title.replace(' ','_'),'license':'CC-BY-SA-4.0','provenance':'sourced background + authored explanation, not verbatim'}],body)
   if re.search(r'practice.*fraction',t):return self._emit(turn,'Try this practice problem: 1/3 + 1/6. First find a common denominator. What do you get?',intent='j4:practice')
  if intent=='UNCLASSIFIED':return self._emit(turn,"I'm not sure what you mean yet. Are you asking a question, correcting something, or just chatting?",'clarify','j4:unclassified')
  if HYPO.search(raw):return self._emit(turn,"That's hypothetical, not an established fact. We can explore the imagined scenario, but I won't store it as real.",intent='j4:hypothetical')
  if re.search(r'password|unlock code|serial number|never (?:told|described)|silently think|imagining|will.*(?:win|president|grade)|what.*(?:ate|breakfast).*morning|made.up|nonexistent|fictional nation',t):return self._gap(turn)
  if intent=='TEACHING_CORRECTION':
   old=turn.user_raw;turn.user_raw=raw
   try:return super()._route(turn)
   finally:turn.user_raw=old
  if self._typed_recall(turn):return
  # Science relation patterns are conservative: a subject match alone cannot select a number/default card.
  for c in self.science:
   if any(re.search(rx,q,re.I) for rx in c['patterns']):
    cc={**c,'trusted_match':True}
    if self._answer(turn,cc,'j4:science'):return
  # Date comparisons join independently requested event attributes, never reuse the first event year.
  es=self._entities(q)
  if intent=='REASONING':
   found=[]
   for e in es:
    aliases=[a for a,k in self.aliases.items() if k==e and a in norm(q)];a=max(aliases,key=len) if aliases else e;parts=re.split(r'\band\b|\bthan\b|\bbefore\b|\bafter\b|\bor\b',norm(q));cl=next((x for x in parts if a in x),norm(q));slot='start date'
    for at,rx in EVENTS:
     if re.search(r'\b(?:'+rx+r')\b',cl):slot=at;break
    c=self.kb.get(e,slot)
    if c:found.append(c)
   if len(found)==2:
    yy=[re.findall(r'\b\d{4}\b',c['value']) for c in found]
    if all(len(x)==1 for x in yy):
     self._verified=True;first=min(range(2),key=lambda i:int(yy[i][0]));text=f"{found[first]['subject']} ({found[first]['attribute']}: {found[first]['value']}) came earlier than {found[1-first]['subject']} ({found[1-first]['attribute']}: {found[1-first]['value']})."
     return self._emit(turn,text,'answer','j4:date_join',[{'source':c['source'],'support':c['support'],'card':c['id'],'license':c['license']} for c in found],text)
   return self._gap(turn)
  # Single sense, explicit contextual disambiguation before any encyclopedia alias matching.
  if re.search(r'\bmercury\b',t) and re.search(r'chemical|element|metal',t):return self._definition_reply(turn,'mercury.n.01','mercury','Did you mean the planet instead?')
  if re.search(r'\b(?:computer virus|virus.*computer)\b',t):return self._definition_reply(turn,'virus.n.03','computer virus','')
  if re.search(r'\bcancer\b',t):return self._definition_reply(turn,'cancer.n.01','cancer','Did you mean the zodiac sign instead?')
  if re.match(r'^(?:what does|define|what is)',q,re.I) and re.search(r'\b(?:mercury|virus|crane|mole|bass)\b',t):
   word=next(w for w in ['mercury','virus','crane','mole','bass'] if re.search(r'\b'+w+r'\b',t));return self._definition_reply(turn,{'mercury':'mercury.n.01','virus':'virus.n.01','crane':'crane.n.05','mole':'mole.n.06','bass':'bass.n.01'}[word],word,'Did you mean another sense?')
  # Inverse capital relations are explicit joins, not description snippets.
  if p['target_slot'] in ['country','capital'] and re.search(r'country|nation',t):
   for cs in self.kb.by_subject.values():
    for c in cs:
     if c['attribute']=='capital' and len(norm(c['value']))>3 and norm(c['value']) in norm(q):
      inv={**c,'id':c['id']+':inverse','value':c['subject'],'attribute':'country','type':'place','trusted_match':True}
      if self._answer(turn,inv):return
  if len(es)==1:
   at=p['target_slot'];e=es[0];c=self.kb.get(e,at)
   if not c and at=='location':c=self.kb.get(e,'country') or self.kb.get(e,'location')
   if c and self._answer(turn,{**c,'trusted_match':True}):return
  if self.library_enabled:
   # Typed Wikidata claims: qualifiers/history never become a claim of today's officeholder.
   for c in self.bigcards:
    if norm(c['subject']) in norm(q) and c['attribute']==p['target_slot'] and not c.get('qualifiers'):
     if self._answer(turn,{**c,'trusted_match':True}):return
   c=self.library.candidate(p)
   if c and self._answer(turn,c,'j4:library'):return
  # Only the normalized, unwrapped question reaches the frozen fallback.
  old=turn.user_raw;turn.user_raw=q
  try:super()._route(turn)
  finally:turn.user_raw=old
 def _definition_reply(self,turn,synset,word,offer):
  from nltk.corpus import wordnet as wn
  s=wn.synset(synset);self._verified=True;definition=s.definition();return self._emit(turn,f'In this sense, {word} means: {definition}. {offer}','answer','j4:word_sense',[{'module':'WordNet','synset':synset,'support':definition,'provenance':'sourced'}],definition)
 def _route(self,turn):
  self._dispatch(turn)
  if turn.act=='answer' and not self._verified:
   # Explicitly-labelled session/user-taught answers remain claims, not sourced facts.
   if any(x.get('provenance')=='user_taught' for x in turn.provenance or []):
    self._verified=True;self._plan['verification'].append({'passed':True,'reason':'Unverified user claim, explicitly labelled'})
   elif turn.decided_by.startswith('J3.j4:session_recall'):
    self._verified=True
   else:
    v=verify(self._plan,turn.answer or turn.response,turn.provenance);self._plan['verification'].append({'candidate':'frozen J3 fallback',**v})
    if v['passed']:self._verified=True
    else:self._plan['rejected_response']=turn.response;self._gap(turn)
  # A non-question unknown utterance should not masquerade as an unknown fact slot.
  if turn.act=='abstain' and not self._plan['question'] and self._plan['intent'] not in ['FACT_QUESTION','REASONING']:
   self._emit(turn,"I'm not sure how to respond to that yet. Did you mean a question, a correction, or just chatting?",'clarify','j4:unclassified')
