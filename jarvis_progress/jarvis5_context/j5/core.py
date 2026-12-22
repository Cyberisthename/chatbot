"""J5: context-first dialogue acts and explicit expected-next state, wrapping frozen live J4.
Not a general language model. Facts/calculation/teaching retain J4's independent route.
"""
import sys,re,json,copy,time
from pathlib import Path
H=Path(__file__).resolve().parent.parent;BASE=H.parent/'jarvis4_world';sys.path.insert(0,str(BASE))
from j4.core import Jarvis4
from j4.understanding import plan
from j4.tutor import calculate
from .acts import normalize,reciprocal,rules,expectation,topic_change,NEG,POS
class Jarvis5(Jarvis4):
 def __init__(self,*args,mode='combined',**kwargs):
  kwargs.update(library=False,opinions_enabled=False);kwargs.setdefault('store_path',H/'store/taught_facts.jsonl');kwargs.setdefault('log_dir',H/'logs');super().__init__(*args,**kwargs)
  self.mode=mode;self.local_intent=None
  if mode!='rules':
   from .model import LocalIntent
   self.local_intent=LocalIntent()
  self.diag['j4']['variant']='J5-context-'+mode;self.diag['j5']={'mode':mode,'context_state':True,'local_classifier':mode!='rules','no_answer_time_network':True,'facts_engine':'frozen J4 understanding-only','library':False,'opinions':False};self.j5_trace=Path(kwargs['log_dir'])/'context_traces.jsonl'
 def context(self):return self.state.focus.setdefault('j5_context',{'expected':{'kind':'NONE','asked':None,'options':[]},'topic':None,'counts':{},'last_act':'NONE','last_reply':'','notes':[],'last_fact':None,'practice':None})
 def vary5(self,tag,options):
  c=self.context()['counts'];i=c.get(tag,0);c[tag]=i+1;return options[i%len(options)]
 def _turn(self,turn):
  c=self.context();c['turn_count']=c.get('turn_count',0)+1;before=copy.deepcopy(c['expected']);self._j5={'expected_before':before,'previous_act':c['last_act'],'normalized':normalize(turn.user_raw),'mode':self.mode};self._expect_override=None
  try:super()._turn(turn)
  finally:
   c=self.context();nxt=self._expect_override or expectation(turn.response,turn.act);nxt['topic']=c.get('topic');c['expected']=nxt;c['last_act']=self._j5.get('selected_act') or turn.intent or turn.act;c['last_reply']=turn.response;c['last_user']=turn.user_raw
   if turn.act=='answer' and not turn.decided_by.startswith('J3.j5:'):
    c['last_fact']={'turn':c['turn_count'],'slot':self._plan.get('target_slot'),'type':self._plan.get('expected_type'),'query':self._plan.get('query'),'value':turn.answer,'provenance':turn.provenance}
   self._j5.update(expected_after=copy.deepcopy(nxt),final_act=turn.act,decided_by=turn.decided_by);turn.j5_decision=self._j5
   with self.j5_trace.open('a') as f:f.write(json.dumps({'session':self.state.session_id,'turn':turn.turn_id,'user':turn.user_raw,'decision':self._j5,'reply':turn.response},default=str)+'\n')
 def _emit(self,turn,text,act='chitchat',intent='j4:conversation',provenance=None,answer=None):
  if 'Are you asking a question, correcting something, or just chatting?'in text:
   c=self.context();asked=c['expected'].get('asked');topic=c.get('topic');fragment=turn.user_raw[:100]
   text=(f'When you say “{fragment}”, are you answering my last question about {topic or "what you wanted to discuss"}?' if asked else f'I did not follow “{fragment}”. What part would you like me to focus on?');intent='j5:specific_clarification'
  return super()._emit(turn,text,act,intent,provenance,answer)
 def say(self,turn,text,act='chitchat',semantic='ACK',expected=None):
  self._j5['selected_act']=semantic;self._j5['epistemic_class']='conversation_policy'
  if expected:self._expect_override={'kind':expected,'asked':text if '?'in text else None,'options':[]}
  return self._emit(turn,text,act,'j5:context:'+semantic.lower(),[{'module':'J5.context_policy','provenance':'conversation_policy','facts_asserted':False,'expected_before':self._j5['expected_before']['kind']}])
 def remember_personal(self,text):
  if len(text.split())<3 or re.match(r'^(?:who|what|when|where|why|which|how)\b',text,re.I):return
  c=self.context()
  if text not in c['notes']:c['notes'].append(text)
  notes=self.dialogue.ctx(self.state)['user_notes']
  if text not in notes:notes.append(text)
  m=re.search(r'\b(?:learning|enjoy|painted|training for|playing)\s+(.+?)[.!]*$',text,re.I)
  if m:c['topic']=m[1]
 def clear_topic(self,topic):
  c=self.context();c['topic']=topic;c['last_fact']=None;c['practice']=None;c['expected']={'kind':'NONE','asked':None,'options':[]}
  for name in ['n12_pending_q','pending_q','j3_entity','n12_it','j4_gap_request']:self.state.focus.pop(name,None)
 def delegate(self,turn,rewritten=None):
  if rewritten:
   old=turn.user_raw;turn.user_raw=rewritten;self._plan=plan(rewritten,self.state);turn.j4_decision=self._plan;self._j5['resolved_question']=rewritten
   try:return super()._dispatch(turn)
   finally:turn.user_raw=old
  return super()._dispatch(turn)
 def fact_followup(self,text):
  c=self.context();last=c.get('last_fact');m=re.match(r'^(?:and|how about|what about)\s+(.+?)[?.!]*$',text.strip(),re.I)
  if not last or not m or c.get('turn_count',0)-last.get('turn',0)>2:return None
  entity=m[1].strip(' ?!.');slot=last['slot']
  if len(entity.split())>7 or reciprocal(text) or entity.lower() not in self.aliases:return None
  if slot in ['capital','currency','language']:return f'What is the {slot} of {entity}?'
  if slot in ['author','composer','artist']:return {'author':'Who wrote ','composer':'Who composed ','artist':'Who painted '}[slot]+entity+'?'
  return None
 def _dispatch(self,turn):
  c=self.context();raw=turn.user_raw;t=normalize(raw);z=t.lower();exp=c['expected']['kind'];p=self._plan
  rewritten=self.fact_followup(t)
  if rewritten:self._j5['selected_act']='FACT_FOLLOWUP';self._j5['route']='grounded prior slot';return self.delegate(turn,rewritten)
  change=topic_change(t)
  if change:
   self.clear_topic(change);remainder=change
   if re.match(r'^(?:what|who|where|when|why|which|calculate|compute|solve|differentiate|integrate)\b',remainder,re.I):return self.delegate(turn,remainder)
   return self.respond(turn,'TOPIC_CHANGE',t)
  # Hard firewall: no learned social label can steal factual, computational or teaching work.
  if raw.startswith('/') or p['intent'] in ['CALCULATION','TEACHING_CALCULATION','TEACHING_CORRECTION','CONTEXT_REFERENCE','CAPABILITY','TUTOR_BOUNDARY','ETHICS','OPINION','REASONING']:
   self._j5['route']='protected '+p['intent'];return self.delegate(turn)
  if self.state.focus.get('n12_pending_q') and re.match(r'^(?:it|that|he|she)\b.*\d',raw,re.I):self._j5['route']='pending taught answer';return self.delegate(turn)
  if exp=='PRACTICE_ANSWER' and c.get('practice') and re.fullmatch(r'[-+\d./() ]+[.!]*',raw):
   a=calculate(raw.strip(' .!'));expected=calculate(c['practice']['expression'])
   if a and expected:
    self._verified=True;correct=a[1]==expected[1];self._j5['selected_act']='PRACTICE_ANSWER';self._expect_override={'kind':'PRACTICE_MORE','asked':'Want another practice problem?','options':[]}
    return self._emit(turn,('Correct — 'if correct else 'I checked it locally: ')+c['practice']['expression']+' = '+expected[1]+'. Want another practice problem?','chitchat','j5:practice_check',[{'module':'SymPy','provenance':'local_computation','input':c['practice']['expression']}])
  is_short_recip=reciprocal(t) and len(t.split())<=15
  # Real wh/yes-no factual questions are J4's responsibility, except explicit social reciprocals/practice.
  social_q=bool(re.search(r'\bpractice\b',z) or is_short_recip)
  if p['question'] and p['intent'] in ['FACT_QUESTION','TUTOR'] and not social_q:
   self._j5['route']='protected fact/tutor question';return self.delegate(turn)
  prediction=self.local_intent.predict(t,exp,c['last_act'],c['expected'].get('asked') or c['last_reply']) if self.local_intent else None;rule=rules(t,exp);self._j5.update(rule_act=rule,classifier=prediction)
  selected=rule if self.mode in ['rules','combined'] else None
  if not selected and prediction and prediction['confidence']>=(.48 if self.mode=='classifier' else .65):selected=prediction['label']
  self._j5['selected_act']=selected;self._j5['answered_expected_question']=exp!='NONE';self._j5['reciprocal']=is_short_recip
  # Context compatibility is shared by all ablations; model confidence is not permission to fabricate a fact.
  if selected in ['FACT','OTHER',None]:
   if exp in ['WELLBEING','DETAIL','ACTIVITY','OPEN_REPLY','ACTIVITY_CHOICE','SUPPORT_CHOICE'] and not p['question']:
    selected='DETAIL';self._j5['selected_act']=selected;self._j5['route']='context-compatible open answer'
   else:return self.delegate(turn)
  return self.respond(turn,selected,t)
 def respond(self,turn,label,text):
  c=self.context();exp=self._j5['expected_before']['kind'];z=text.lower();negative=bool(re.search(NEG,z) or re.search(r'not.*(?:good|great|fine)|overwhelmed|hard day|feeling down',z));positive=bool(re.search(POS,z)) and not negative
  if label=='GREET':
   c['last_fact']=None
   return self.say(turn,self.vary5('greet',["Hey! How's your day going?","Hi — good to hear from you. How are you doing?","Hello! What's your day been like?"]),semantic=label,expected='WELLBEING')
  if label=='RECIPROCAL':
   pre='I hear you — sounds like it has been a rough one. ' if negative else self.vary5('recip_ack',['Glad to hear it! ','Good to hear. ','Got you. ']) if positive else 'Got you. '
   body=self.vary5('self_status',["I'm here and ready to chat. What are you up to?","I'm ready to help or just hang out here. What are you doing today?","I'm here, following along. What's been on your mind?"])
   if re.match(r'^(?:how are you|what are you doing|how about you|what about you|you|yourself)[?!. ]*$',z):pre=''
   self.remember_personal(text);return self.say(turn,pre+body,semantic=label,expected='ACTIVITY')
  if label=='TOPIC_CHANGE':
   topic=c.get('topic') or topic_change(text) or 'something else'
   if re.search(r'\bmy day\b',topic,re.I):body='Sure — back to your day. What part would you like to talk about?'
   else:body=f'Sure — we can switch to {topic}. What would you like to start with?'
   return self.say(turn,body,semantic=label,expected='DETAIL')
  if label=='PRACTICE':
   if re.search(r'biology|chemistry|history|physics|grammar',z):return self.say(turn,'Sure — which concept would you like to practice? We can work through a similar example together.',semantic=label,expected='DETAIL')
   n=c['counts'].get('practice',0);c['counts']['practice']=n+1;expr=['8 + 5','6 + 9','12 - 4'][n%3];c['practice']={'expression':expr};c['topic']='arithmetic practice';return self.say(turn,f'Try this addition practice problem: {expr}. What do you get?',semantic=label,expected='PRACTICE_ANSWER')
  if label=='SUPPORT_LISTEN':return self.say(turn,"I'm listening — no advice unless you ask. What would you like to get off your chest?",semantic=label,expected='DETAIL')
  if label=='SUPPORT_DISTRACT':c['topic']='a light distraction';return self.say(turn,'Sure — we can take a break from that. Would you rather chat about a hobby or try a tiny word game?',semantic=label,expected='ACTIVITY_CHOICE')
  if label=='SUPPORT_IDEAS':return self.say(turn,'We can think of one small next step together. What part feels most manageable right now?',semantic=label,expected='DETAIL')
  if label in ['SOCIAL_STATE','PERSONAL','DETAIL','WELLBEING_POS']:
   self.remember_personal(turn.user_raw)
   if negative:
    self.state.focus['j4_distress']=True;prefix='That sounds exhausting.' if re.search(r'tired|sleepy|exhaust|worn out',z) else 'That sounds stressful.' if re.search(r'worried|anxious|nervous|stressed|overwhelmed',z) else 'I hear you — that sounds difficult.'
    return self.say(turn,prefix+' '+self.vary5('support',['Would you like ideas, a distraction, or just someone to listen?','Want to talk it through, or would a distraction help? I can just listen too.','We can take it slowly. Would you like me to listen or help think of ideas?']),semantic=label,expected='SUPPORT_CHOICE')
   if positive:return self.say(turn,self.vary5('positive',["Nice — glad to hear that. What was the best part?","That sounds good. Want to tell me a little more?","Good to hear. What are you up to next?"]),semantic=label,expected='DETAIL')
   quote=turn.user_raw.strip()[:160]
   return self.say(turn,self.vary5('personal',[f'I’m following — you said “{quote}”. What has that been like for you?',f'Got it: “{quote}”. Want to tell me a little more?',f'Thanks for telling me: “{quote}”. What part would you like to talk about?']),semantic=label,expected='DETAIL')
  if label=='THANKS':return self.say(turn,self.vary5('thanks',["You're welcome. I'm here if you want to keep talking.","Anytime — glad this helped.","Of course. We can keep going or leave it there."]),semantic=label)
  if label=='BYE':return self.say(turn,self.vary5('bye',['Take care — talk later.','See you next time.','Bye for now.']),semantic=label)
  if label in ['ACK','YES','NO','UNCERTAIN','QUIET','LAUGH','EMPHASIS']:
   if exp=='TEACH_OR_DECLINE':
    if label in ['NO','UNCERTAIN']:self.state.focus.pop('n12_pending_q',None);return self.say(turn,"No worries — I won't guess or store an answer you haven't given me.",semantic=label)
    return self.say(turn,"Go ahead — what would you like to tell me? I'll keep it as your unverified claim, not established fact.",semantic=label,expected='TEACH_OR_DECLINE')
   if label=='QUIET':return self.say(turn,'Fair enough — a quiet moment. We can just chat or practice something small. Which sounds better?',semantic=label,expected='ACTIVITY_CHOICE')
   if label=='NO':return self.say(turn,"No pressure. We can pause or change the topic whenever you want.",semantic=label)
   if label=='UNCERTAIN':return self.say(turn,"That's okay — you don't have to know exactly yet. Want a little time, or shall we keep it light?",semantic=label,expected='ACTIVITY_CHOICE')
   if label=='LAUGH':return self.say(turn,self.vary5('laugh',['Haha, got you. Want to keep going?','I’m with you. What came next?','Fair enough — we can keep it light.']),semantic=label,expected='DETAIL')
   if label=='EMPHASIS':return self.say(turn,"For real — I'm following what you mean. Want to say more about that?",semantic=label,expected='DETAIL')
   if exp in ['DETAIL','ACTIVITY','ACTIVITY_CHOICE','SUPPORT_CHOICE','OPEN_REPLY']:
    return self.say(turn,self.vary5('context_ack',["Got you. We can take it one part at a time — what would you like to say next?","I'm following. No need to make it a formal question; tell me more if you want.","Okay — we can stay with that, or switch topics if you'd rather."]),semantic=label,expected='DETAIL')
   return self.say(turn,self.vary5('ack',["Got it — I'm here when you're ready.","Sounds good. We can keep going.","Okay, no rush."]),semantic=label)
  return self.delegate(turn)
