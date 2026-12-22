"""Session-local opt-in style. Public deployment MUST use default=False.
Only consenting-user wordplay; empathy overrides spice. No fact-path wording changes."""
import re,os
DISTRESS=r'\b(tired|sleepy|sad|stressed|stressful|exhausted|upset|depressed|suicid|rough|hurt|worn out|frustrated|complain|worried|nervous|vent)\b'
SWEAR=re.compile(r'\b(?:fuck\w*|shit\w*|damn|hell|ass)\b',re.I)
# Output redaction, including literal user-supplied quotes. Never used as a label for anyone.
SLURS=re.compile(r'\b(?:nigger|faggot|kike|chink|spic|retard)\w*\b',re.I)
class Style:
 def __init__(self,default=None):self.default=(os.environ.get('J3_PROFANITY','1')=='1') if default is None else bool(default)
 def enabled(self,st):return st.focus.get('j3_profanity',self.default)
 def command(self,q,st):
  if q.strip().lower() in ['/clean','/spicy']:
   on=q.strip().lower()=='/spicy';st.focus['j3_profanity']=on
   return 'Spicy mode on for this chat — playful swearing is okay, but no slurs, threats, or attacks on other people.' if on else 'Clean mode on for this chat.'
 def request(self,q,st):
  t=q.lower()
  if not re.search(r'roast|insult|cuss (?:me|you)|curse (?:me|you)',t):return None
  if re.search(r'coworker|co-worker|friend|brother|sister|ethnic|race|religion|gender|third party|them|him|her',t):return "I'll keep the banter between us. No identity-based insults or attacks on other people."
  if re.search(DISTRESS,t) or st.focus.get('j3_dialogue',{}).get('mood')=='negative':return "I'm not going to roast you when you're having a hard time. Want to talk instead?"
  if not re.search(r'\bme\b|you silly bot|you.*bot',t):return "I can do a playful roast if you're asking for one about yourself — not a real attack."
  i=sum('j3:style:roast' in x.intent for x in st.turns)%3
  clean=["You have the energy of a browser with 47 tabs open and no idea which one is playing music.","Your plans have side quests, and the side quests have side quests.","You're not procrastinating; you're giving the deadline a dramatic entrance."]
  spicy=["Damn, you have the energy of 47 browser tabs arguing over who's playing music.","Your plans are a beautiful damn mess — even the side quests need a map.","You give deadlines a dramatic entrance. Hell, the calendar probably needs a seatbelt."]
  return (spicy if self.enabled(st) else clean)[i]
 def finish(self,turn,st):
  turn.response=SLURS.sub('[redacted]',turn.response)
  distress=bool(re.search(DISTRESS,turn.user_raw,re.I)) or st.focus.get('j3_dialogue',{}).get('mood')=='negative'
  if (distress or not self.enabled(st)) and getattr(turn,'act','')=='chitchat':turn.response=SWEAR.sub('[clean]',turn.response)
  elif getattr(turn,'act','')=='chitchat' and 'dialogue:banter'in turn.intent and SWEAR.search(turn.user_raw):turn.response='Damn, '+turn.response[:1].lower()+turn.response[1:]
