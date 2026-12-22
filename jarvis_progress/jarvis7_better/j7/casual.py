"""Executable conversational policy, not a trained dialogue model or outside API."""
import re
NEG=r'tired|sleepy|exhaust|worn out|drained|sad|feeling.*low|feel.*low|upset|rough|worried|nervous|stressed|overwhelmed|frustrated|hard afternoon'
JOKES=["Why did the bicycle fall over? It was two-tired.","What do you call a bear with no teeth? A gummy bear.","Why did the math book look worried? Too many problems."]
def norm(q):return q.lower().replace('’',"'").strip(' !?.')
class Casual7:
 def respond(self,q,st,engine):
  z=norm(q);ctx=st.focus.setdefault('j7_social',{'notes':[],'topic':None,'last':None,'jokes':0,'listen':False,'game':False});p=engine._plan;c=engine.context()
  def say(text,semantic='CASUAL',expected=None,act='chitchat',support=None):
   ctx['last']=semantic;return {'text':text,'semantic':semantic,'expected':expected,'act':act,'support':support}
  def note(topic=None,tags=()):
   if not any(n['text']==q for n in ctx['notes']):ctx['notes'].append({'text':q,'topic':topic,'tags':list(tags)})
   engine.remember_personal(q)
   if topic:ctx['topic']=topic;c['topic']=topic
  if q.startswith('/'):return None
  # Prefix-only rewrites: no social router can swallow an embedded factual task.
  m=re.match(r'^(?:actually|anyway|switching gears|new topic|lets switch gears|let\x27s switch gears)[,: ]+(.+)$',q,re.I)
  if m and re.match(r'^(?:what|who|when|where|why|how many|calculate|compute|solve)\b',m[1],re.I):
   ctx.update(topic=None,listen=False,game=False);engine.clear_topic(None);return {'delegate':m[1]}
  if re.search(r'\b(?:do you|can you|are you).*(?:feel|feelings|emotion|pretend|human|hobb)',z) or re.search(r'what about you.*hobb',z):
   return say("I don't have human feelings, experiences, or hobbies. I'm here to chat, explore ideas, and help — not pretend to have a human day. What have you been enjoying?",'SELF_STATUS','DETAIL')
  # Precisely scoped personal recall, never guesses based on an encyclopedia entry.
  recall=bool(re.search(r'remind me|(?:what|which).*(?:did i|i (?:tell|mention)|was i working|my hobby)',z))
  if recall:
   notes=ctx['notes'];matches=notes
   if 'hobby'in z:matches=[n for n in notes if 'hobby'in n['tags']]
   elif 'sport'in z:matches=[n for n in notes if 'sport'in n['tags']]
   elif 'working'in z:matches=[n for n in notes if 'project'in n['tags']]
   if matches:
    n=matches[-1];return say('Earlier you told me: “'+n['text']+'”. That is your account, not independently verified.', 'PERSONAL_RECALL',act='answer',support=n['text'])
   # Use frozen history for notes it collected before J7's router, but no fabricated fallback.
   if not notes and c.get('notes'):
    return None
   return say("You haven't told me that in this session, so I won't guess. What would you like me to remember?",'PERSONAL_GAP','DETAIL')
  if re.search(r'^(?:i am|i\x27m|i feel|im |feeling|i had|now i feel)',z) and re.search(NEG,z):
   note(tags=('feeling',));ctx['listen']=False;st.focus['j4_distress']=True;engine.dialogue.ctx(st)['mood']='negative'
   prefix='That sounds exhausting.' if re.search(r'tired|sleepy|exhaust|worn out|drain',z) else 'That sounds rough.'
   return say(prefix+' Want to talk about it, have a distraction, or just have me listen?', 'SOCIAL_STATE','SUPPORT_CHOICE')
  if re.search(r'just (?:listen|hear me)|no advice|do not want solutions|don\x27t want solutions',z):
   ctx['listen']=True;return say("I'm listening — no advice unless you ask. What's on your mind?",'SUPPORT_LISTEN','DETAIL')
  if re.search(r'i (?:am|feel|\x27m).*(?:okay|better|fine) now',z):
   ctx['listen']=False;st.focus['j4_distress']=False;engine.dialogue.ctx(st)['mood']='neutral'
  if p['intent'] in ['CALCULATION','TEACHING_CALCULATION','TEACHING_CORRECTION','TUTOR_BOUNDARY','CAPABILITY']:return None
  # Pure social talk-about requests, not questions about the world's facts.
  m=re.search(r'(?:talk|chat) about (.+?)(?: (?:for a minute|instead|now))?$',z)
  change=re.search(r'(?:new topic|switch(?:ing)? (?:gears|to)|back to)[: ]+(.+)$',z)
  if m or change:
   topic=(m or change)[1].strip(' ?!.');ctx.update(topic=topic,listen=False,game=False);engine.clear_topic(topic)
   return say('Sure — '+topic+'. What part would you like to talk about?', 'TOPIC_CHANGE','DETAIL')
  if re.search(r'tell.*joke|one more joke|something (?:silly|funny)|make me laugh',z) or (ctx['last']=='JOKE' and re.search(r'another|one more',z)):
   i=ctx['jokes'];ctx['jokes']+=1;return say(JOKES[i%len(JOKES)],'JOKE')
  if ctx['last']=='JOKE' and re.search(r'haha|terrible|bad|groan|lol',z):return say('Fair. That pun deserves a groan, not an award. Want to try one on me?', 'BANTER','DETAIL')
  if re.search(r'\bbored\b',z):return say('Want a tiny word game, a joke, or just a chat about something you like?', 'BORED','ACTIVITY_CHOICE')
  if re.search(r'word game',z):ctx['game']=True;return say('Word chain: name an animal, then we use its last letter for the next word. What animal do you choose?', 'WORD_GAME','DETAIL')
  if ctx['game'] and re.fullmatch(r'[a-z]{2,20}',z):return say('You picked “'+q+'”. Next word starts with '+z[-1].upper()+'. What would you pick?', 'WORD_GAME','DETAIL')
  if re.search(r'can we just (?:hang|chat)|keep it casual|hang out here',z):return say('Sure — we can just hang out and chat. No formal question needed.', 'HANGOUT','DETAIL')
  if re.search(r'^(?:hey|hello|hi)[, ]+how (?:is|are|s)',z) or re.match(r'^how (?:is everything|are things)',z):return say("I'm here and ready to chat. How are things with you?",'RECIPROCAL','WELLBEING')
  if re.search(r'not much.*chill|just chill',z):return say('A quiet, chill moment then. Want to talk about something, or keep it light?', 'QUIET','DETAIL')
  if re.search(r'catch you later|talk (?:to you )?later',z):return say('Take care — catch you later.', 'BYE')
  if re.search(r'what about you|how about you|hbu|wbu',z) and len(z.split())<15:
   return say("I'm here and ready to chat. I don't have human experiences or a day of my own. What are you up to?",'RECIPROCAL','ACTIVITY')
  if re.search(r'ask me (?:something|a question)',z):return say('What do you enjoy most about '+(ctx['topic'] or c.get('topic') or 'what you are working on')+'?', 'ASK_FOLLOWUP','DETAIL')
  # No subjective answer may replace facts, opinions, hypotheticals, or teaching.
  if p['question'] or p['intent'] in ['FACT_QUESTION','TUTOR','TUTOR_BOUNDARY','ETHICS','OPINION','REASONING']:return None
  m=re.search(r'(?:been learning|started learning|learning|started making|working on|working with|i play)\s+(.+?)(?: (?:lately|on saturdays|today))?$',z)
  if m:
   topic=m[1];tags=['hobby']
   if re.search(r'volleyball|basketball|football|soccer|tennis|swim|sport',topic):tags.append('sport')
   if re.search(r'making|working on|project',z):tags.append('project')
   note(topic,tags);return say('Nice — '+topic+'. What got you interested in it?', 'PERSONAL','DETAIL')
  if re.search(r'i finally|finally.*finish|i.*finished|i.*got.*done',z):
   note();return say('Nice — you said “'+q+'”. What part are you most pleased with?', 'POSITIVE','DETAIL')
  # Follow-up details retain their actual wording and a specific topic rather than inventing facts.
  if (ctx['listen'] or ctx['topic'] or c['expected']['kind']=='DETAIL') and re.match(r'^(?:i |my |the |mostly |it |that )',z) and len(z.split())>=3:
   note();return say('You said “'+q+'”. '+("I'm listening. What happened next?" if ctx['listen'] else 'What was that part like for you?'), 'DETAIL','DETAIL')
  return None
