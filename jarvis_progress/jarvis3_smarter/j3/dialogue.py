"""Session-local conversation policy plus a reviewed offline human-response prefix bank.
No arbitrary corpus response can assert a fact. User details come only from their own turns.
Pattern adaptations are marked. Data: Rashkin et al. 2019, CC-BY-NC-4.0, research use."""
import json,re
from pathlib import Path
BANK=json.load(open(Path(__file__).resolve().parent.parent/'knowledge/dialogue_bank.json'))
NEG=r'\b(tired|sleepy|exhausted|worn out|stressed|stressful|sad|upset|frustrated|rough|rotten|ignored|bad day|hard day|dismissed|not enough|nothing i do|nervous|worried|lonely|bored|hurt|angry|awful|complain)\b'
POS=r'\b(excited|happy|cheerful|proud|passed|celebrate|amazing|really nice|grew|finally|came out|great news)\b'
class Dialogue:
 def ctx(self,st):return st.focus.setdefault('j3_dialogue',{'used':[],'user_notes':[],'topic':None,'mood':None})
 def vary(self,ctx,tag,options):
  old=ctx['used'];n=sum(x[0]==tag for x in old);available=[x for x in options if x not in [r[1] for r in old]]
  text=available[0] if available else options[n%len(options)]
  old.append((tag,text));return text
 def prefix(self,ctx,mood):
  rs=[r for r in BANK if r['mood']==mood];texts=[r['text'] for r in rs]
  p=self.vary(ctx,mood,texts);r=next(r for r in rs if r['text']==p)
  return p,r
 def capability(self,q):
  t=q.lower()
  if not re.search(r'\b(?:what can you do|what you can (?:actually )?do|your (?:abilities|capabilities)|(?:can|could|are you able to|are you capable of|do you know|do you understand)\s+(?:you\s+)?(?:actually\s+)?(?:math|arithmetic|algebra|calculus|work out|solve|help me|see|access|understand|advanced|quantum|screen))\b',t):return None
  if re.search(r'screen|see|access',t):return "I can't see your screen or access your accounts. Here I can only work with what you type and my local files."
  if re.search(r'quantum|advanced|understand',t):return "I have limited offline notes, not expert understanding of that subject. I can look for a sourced definition, but I shouldn't claim expertise I don't have."
  if re.search(r'math|arithmetic|algebra|calculus|sums|equation|work out|solve',t):return 'Yes — I have a local math engine for arithmetic, polynomial equations up to degree four, and polynomial derivatives and integrals. Try "solve x^2 - 9 = 0". I have limits beyond those forms.'
  return "I can chat, keep track of what you say in this session, answer facts from local source notes, remember taught facts as unverified, and do limited arithmetic and polynomial math. I can't browse or call an outside model for an answer."
 def recall(self,t,ctx):
  if not re.search(r'\b(?:what did i|what was i|remind me|who helped|what hobby|what.*said.*enjoy)\b',t):return None
  notes=ctx['user_notes']
  if not notes:return "You haven't shared that in this chat yet. Want to tell me?"
  if re.search(r'who|help',t):
   c=[n for n in notes if re.search(r'help|friend|brother|sister',n,re.I)]
  elif re.search(r'grow|plant',t):c=[n for n in notes if re.search(r'grew|grow|plant|garden',n,re.I)]
  elif re.search(r'upset|rough|work|complain',t):c=[n for n in notes if re.search(NEG,n,re.I)]
  elif re.search(r'hobby|start|learn',t):c=[n for n in notes if re.search(r'start|learn|practic',n,re.I)]
  elif re.search(r'enjoy|like|love',t):c=[n for n in notes if re.search(r'enjoy|like|love',n,re.I)]
  else:c=notes
  if not c:return "I don't have that detail from this chat. Want to tell me?"
  return 'Earlier in this chat, you said: “'+'” And: “'.join(c[-2:])+'” — that is from you, not independently checked.'
 def respond(self,q,st):
  t=q.lower().strip();ctx=self.ctx(st);meta={}
  cap=self.capability(q)
  if cap:return cap,'capability',{'source':'J3 self-capability registry; math_engine.py executed locally'}
  recall=self.recall(t,ctx)
  if recall:return recall,'session_recall',{'source':'session:user','notes':ctx['user_notes'][-4:]}
  if re.search(r"what (?:did i|was the (?:first|original))",t):return None
  # Topic changes explicitly detach the earlier fact focus/pending answer.
  if re.search(r'change of topic|change the topic|let.?s talk about|talk about .* instead|anyway.*topic',t):
   m=re.search(r'(?:about|topic[: ,]+)(.+?)(?: instead)?[.!?]*$',q,re.I)
   ctx['topic']=(m[1] if m else 'something new').strip(' .!')
   for k in ['n12_pending_q','pending_q','hist_it','person','it']:st.focus.pop(k,None)
   return f"Sure, let's switch to {ctx['topic']}. What interests you about it?",'topic_change',{'source':'session:user'}
  if re.fullmatch(r'(?:hi|hello|hey|yo|good morning|good evening|good afternoon)(?:[, !.]+(?:jarvis|there|again|good morning))?[, !.]*',t):
   return self.vary(ctx,'greeting',["Hey! How's your day going?","Hi! What's on your mind?","Good to hear from you. Want to chat or work something out?"]),'greeting',{'source':'J3 authored dialogue policy'}
  if re.search(r'^(?:how are you|how.?s it going|how are you doing|what.?s up|yo what.?s up)',t):
   return self.vary(ctx,'howareyou',["I'm here and ready to talk. How are things with you?","Ready for a chat — I don't have a human kind of day, but I'm listening. How's yours?","All set on my end. What's happening with you?"]),'howareyou',{'source':'J3 authored dialogue policy'}
  if re.search(r'\b(?:bye|see you|later|goodnight)\b',t) and len(t.split())<7:
   return self.vary(ctx,'bye',["See you! Take care.","Catch you next time.","Bye for now — glad we chatted."]),'goodbye',{'source':'J3 authored dialogue policy'}
  if re.search(r'\b(?:joke|banter)\b',t) or (re.search(r'\b(?:different|another) one\b',t) and ctx.get('last_act')=='joke'):
   jokes=["Why did the scarecrow get an award? It was outstanding in its field.","Why did the bicycle fall over? It was two-tired.","What do you call a bear with no teeth? A gummy bear.","Why did the math book look worried? Too many problems."]
   out=self.vary(ctx,'joke',jokes);ctx['last_act']='joke';return out,'joke',{'source':'J3 authored wordplay; not factual knowledge'}
  if re.search(r'just.*(?:listen|hear me|vent)|not need advice|don.t need advice|no advice',t):
   ctx['listen_only']=True;return "I hear you. No advice — you can just say what's on your mind.",'listening',{'source':'session:user preference'}
  if re.search(r'\b(?:thanks|thank you|thx|thankful)\b',t) and '?'not in t:
   return self.vary(ctx,'thanks',["You're welcome. I'm glad it helped.","Anytime. I'm here if you want to keep talking.","Of course — and thanks for saying that.","Glad to be useful. What would you like to do next?"]),'thanks',{'source':'J3 authored dialogue policy'}
  if re.search(r'(?:ask me something|ask me a question|what should i do.*celebrat)',t):
   topic=ctx.get('topic')
   if 'celebrat'in t:return "You could mark it with something you enjoy — a favorite snack, a call to someone, or a quiet break. What would feel good to you?",'suggestion',{'source':'J3 suggestions, not facts'}
   return (f"What got you interested in {topic}?" if topic else "What's something you've been enjoying lately?"),'followup',{'source':'session:topic'}
  if re.search(r'^(?:why that|why that one|why\?)',t) and ctx.get('stance_reason'):
   return ctx['stance_reason'],'opinion_reason',{'source':'J3 subjective stance'}
  if re.search(r'\b(?:do you like|favorite|favourite|what about you|what do you prefer)\b',t):return None # Experimental opinion module owns these.
  # Personal statements are conversation, never mistaken for a missing encyclopedia fact.
  personal=bool(re.match(r"(?:i\b|i'm\b|i am\b|my\b|feeling\b|ugh\b)",t))
  mood='negative' if re.search(NEG,t) else 'positive' if re.search(POS,t) else None
  if mood or (personal and not re.search(r'\b(?:remember that|my name is)\b',t)):
   ctx['user_notes'].append(q);ctx['user_notes']=ctx['user_notes'][-30:]
   # Topic is a literal user phrase. Avoid changing words/names or making causal assumptions.
   m=re.search(r'(?:learning|learn|started|start|like|love|enjoy|excited about|trying to play)\s+(.+?)[.!?]*$',q,re.I)
   if m:ctx['topic']=m[1].strip(' .!')
   if mood:
    p,src=self.prefix(ctx,mood);ctx['mood']=mood
    if ctx.get('listen_only'):follow="I'm listening — go on if you want to."
    elif re.search(r'tired|sleepy|worn out|exhaust',t):follow=self.vary(ctx,'rest',["Want to take it easy for a bit, or talk about it?","Would a quiet chat help, or would you rather rest?","What's been taking up your energy?"])
    elif re.search(r'bored',t):follow="Want to try a silly question or pick a topic together?"
    elif mood=='positive':follow=self.vary(ctx,'positive_q',["What was the best part?","Tell me more — what happened?","How are you thinking of marking the moment?"])
    else:follow=self.vary(ctx,'negative_q',["Want to tell me more, or would you prefer a distraction?","What part has been hardest for you?","Do you want ideas, or just a place to vent?"])
    return p+' '+follow,'empathy',src
   if re.search(r'keep.*mind|remember.*chat',t):return "Yes — I'll keep what you've shared in mind for this chat, without treating it as independently verified.",'session_note',{'source':'session:user'}
   if ctx.get('listen_only'):return "I'm listening. You don't have to solve it all in this conversation.",'listening',{'source':'session:user preference'}
   if m:return f"{ctx['topic'][:1].upper()+ctx['topic'][1:]} — what draws you to that?",'interest',{'source':'session:user'}
   return self.vary(ctx,'personal_ack',["I'm following. What happened next?","Tell me a little more about that.","What was that like for you?","Got you. How are you feeling about it?"]),'personal',{'source':'session:user'}
  if re.search(r'just chat|what.*talk about|what.*discuss|can we.*chat|talking',t):
   return "Sure — we can talk about something you're making, a story you like, or how your day's going. What sounds good?",'invitation',{'source':'J3 authored dialogue policy'}
  if re.search(r'\b(?:lol|haha|cheesy|nice|helpful|cool|that helps)\b',t) and len(t.split())<12:
   return self.vary(ctx,'ack',["Fair enough! Want to keep going?","I'll take that. What's next?","Got you — I'm listening.","Ha, I walked into that one."]),'banter',{'source':'J3 authored dialogue policy'}
  if ctx.get('topic') and not re.match(r'^(?:who|what|when|where|why|how|which|is|are|was|were|do|does|did|tell|define)\b',t):
   ctx['user_notes'].append(q)
   return f"Staying with {ctx['topic']}: what do you enjoy most about it?",'topic_followup',{'source':'session:user'}
  return None
