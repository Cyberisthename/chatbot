"""Local text/expectation features and transparent dialogue-act rules (no model API)."""
import re,unicodedata
ABBR={'wbu':'what about you','hbu':'how about you','nm':'not much','nmu':'not much you','idk':'I do not know','idc':'I do not care','fr':'for real','rn':'right now','tbh':'to be honest','ngl':'not going to lie','k':'okay','kk':'okay','aight':'all right','alr':'all right','u':'you','ur':'your','im':'I am','thx':'thanks','ty':'thank you','yep':'yes','yup':'yes','nah':'no','nope':'no','bet':'okay sounds good','kinda':'kind of','sorta':'sort of','wyd':'what are you doing','sup':'what is up'}
NEG=r'\b(?:tired|sleepy|exhausted|worn out|stressed|nervous|worried|anxious|upset|sad|lonely|frustrat\w*|rough|tough|bored|hungry|been better)\b'
POS=r'\b(?:good|great|fine|decent|okay|all right|not bad|fantastic|chillin\w*|relax\w*|happy|excited|proud|finished|nice)\b'
def normalize(s):
 s=unicodedata.normalize('NFKC',s).replace('’',"'");s=re.sub(r"\bi'm\b",'I am',s,flags=re.I);s=re.sub(r'\b(?:whats|what\x27s)\b','what is',s,flags=re.I)
 s=re.sub(r'\b(?:'+ '|'.join(sorted(map(re.escape,ABBR),key=len,reverse=True))+r')\b',lambda m:ABBR[m[0].lower()],s,flags=re.I)
 return re.sub(r'\s+',' ',s).strip()
def reciprocal(s):
 t=normalize(s).lower().strip(' !.,?');return bool(re.search(r'\b(?:what about you|how about you|and you|and yourself|you doing|how are you|what are you doing)\b',t) or re.fullmatch(r'(?:you|yourself)',t) or re.search(r'\b(?:good|fine|decent|great|okay|all right|chillin|not bad)\b.*\byou\b',t))
def topic_change(s):
 s=normalize(s);m=re.search(r'(?:switch(?:ing)? (?:subjects?|topics?|gears)|new (?:topic|subject)|different (?:topic|subject))\s*[:,-]?\s*(.*)|(?:let\x27?s|lets|can we) (?:change the subject|talk|switch(?: back)?|go back)(?: to| about)?\s*(.*)',s,re.I)
 if m:return (m[1] if m[1]is not None else m[2]).strip(' .!?') or 'something else'
 m=re.match(r'^(?:anyway|moving on)[,: ]+(.*)',s,re.I)
 if m:
  rest=re.sub(r'^(?:let\x27?s|lets) talk about\s+','',m[1],flags=re.I);return rest.strip(' .!?') or 'something else'
 return None

def expectation(text,act='chitchat'):
 t=text.lower();kind='NONE';options=[]
 if act=='abstain' and ('tell me'in t or 'teach'in t):kind='TEACH_OR_DECLINE'
 elif 'practice' in t and re.search(r'what (?:do|did) you get|your answer',t):kind='PRACTICE_ANSWER'
 elif re.search(r'how(?:\x27s| is) your day|how are you|how are things with you|day been like|how.*doing',t):kind='WELLBEING'
 elif 'listen'in t and re.search(r'ideas|distraction|talk',t):kind='SUPPORT_CHOICE';options=['listen','ideas','distraction']
 elif re.search(r'what are you up to|what.*doing today|what.*working on',t):kind='ACTIVITY'
 elif re.search(r'chat or|talk or|practice or|pick.*topic',t):kind='ACTIVITY_CHOICE'
 elif re.search(r'what.*part|tell me more|what.*like for you|what happened|best part|weighing on you|want to share|what.*explore|what.*start|what.*most',t):kind='DETAIL'
 elif '?'in t:kind='OPEN_REPLY'
 return {'kind':kind,'asked':text[-500:] if '?'in text else None,'options':options}
def features(text,exp='NONE',prevact='NONE',previous=''):
 return 'expect_'+exp+' previousact_'+prevact+' __utterance__ '+normalize(text).lower()+' __previous_question__ '+previous.lower()[:180]
def rules(text,exp='NONE'):
 t=normalize(text).lower().strip();bare=t.strip(' .!?')
 if topic_change(text):return 'TOPIC_CHANGE'
 if re.search(r'\b(?:thanks|thank you)\b',t):return 'THANKS'
 if reciprocal(text):return 'RECIPROCAL'
 if re.search(r'^(?:hello|hi\b|hey\w*|hiya|yo\b|good (?:morning|afternoon|evening)|morning\b)',t):return 'GREET'
 if re.search(r'\b(?:goodbye|goodnight|bye|see you)\b',t):return 'BYE'
 if re.search(r'\b(?:practice|another one|one more)\b',t) and not re.search(r'tired|exhausted',t):return 'PRACTICE'
 if exp=='SUPPORT_CHOICE':
  if re.search(r'just (?:listen|wanted)|someone.*listen|listen',t):return 'SUPPORT_LISTEN'
  if re.search(r'distract',t):return 'SUPPORT_DISTRACT'
  if re.search(r'ideas|advice|suggest',t):return 'SUPPORT_IDEAS'
 if re.search(NEG,t) and not re.match(r'^(?:what|who|when|where|which|why)\b',t):return 'SOCIAL_STATE'
 if bare in ['not much','nothing much','nothing','same','same here','kind of','sort of','for real','lol','lmao','haha','hahaha','yeah','yes','no','okay','okay sounds good','I do not know'.lower(),'I do not care'.lower()]:
  return {'not much':'QUIET','nothing much':'QUIET','nothing':'QUIET','yes':'YES','yeah':'YES','no':'NO','i do not know':'UNCERTAIN','i do not care':'UNCERTAIN','lol':'LAUGH','lmao':'LAUGH','haha':'LAUGH','hahaha':'LAUGH','for real':'EMPHASIS'}.get(bare,'ACK')
 if re.match(r'^(?:yes|no|okay|right|gotcha|sounds good|that.?s right|nice|no worries)\b',t) and len(t.split())<9:return 'ACK'
 if exp=='WELLBEING' and re.search(POS,t):return 'WELLBEING_POS'
 if re.match(r'^(?:i\b|my\b|just\b|taking\b|mostly\b)',t):return 'PERSONAL'
 if exp in ['DETAIL','ACTIVITY','OPEN_REPLY'] and len(t.split())<14 and not re.match(r'^(?:what|who|why|where|when|which)\b',t):return 'DETAIL'
 return None
