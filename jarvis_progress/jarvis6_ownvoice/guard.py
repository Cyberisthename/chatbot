"""Fail-closed experimental speech gate, NOT an open-domain semantic fact checker.
Only a bounded nonfactual social grammar may pass. Everything else stays J5.
"""
import re,unicodedata
SOCIAL={'GREET','RECIPROCAL','THANKS','BYE','SOCIAL_STATE','SUPPORT_LISTEN','SUPPORT_DISTRACT','QUIET','YES','NO','ACK','UNCERTAIN','LAUGH','EMPHASIS','WELLBEING_POS','PERSONAL','DETAIL','TOPIC_CHANGE'}
PROTECTED={'CALCULATION','TEACHING_CALCULATION','TEACHING_CORRECTION','CONTEXT_REFERENCE','CAPABILITY','TUTOR_BOUNDARY','ETHICS','OPINION','REASONING','TUTOR'}
SENSITIVE=re.compile(r'\b(?:suicid\w*|kill\w*|self[- ]?harm|hurt myself|abuse|assault|overdose|medicine|medical|diagnos\w*|dose|password|token|api.?key|credential|bank|card|social security|address|phone|email|remember|fyi|teach|calculate|compute|solve|capital|oxygen|heart)\b|\d|https?://|@',re.I)
def eligible(message,turn):
 d=getattr(turn,'j5_decision',{});p=getattr(turn,'j4_decision',{})
 if message.startswith('/') or SENSITIVE.search(message):return False,'protected_input'
 if turn.act!='chitchat' or not turn.intent.startswith('j5:context:') or d.get('selected_act') not in SOCIAL:return False,'protected_j5_route'
 if p.get('intent') in PROTECTED:return False,'protected_question_contract'
 # Base J5 already handles genuine factual questions before its social route.
 return True,'social_only'

PHRASES={
 'greeting':{'hi','hello','hey','good morning','good afternoon','good evening'},
 'ack':{'okay','ok','all right','got it','understood','sure','sounds good','no problem','no worries'},
 'thanks':{'thanks','thank you',"you're welcome",'you are welcome'},
 'farewell':{'goodbye','bye','good night','talk to you later','see you later'},
 'question':{'how are you',"how's your day",'how is your day','how is your day going','what would you like to talk about','what is on your mind',"what's on your mind",'want to talk','want to share more','what happened','would you like to talk about it','what are you up to'},
 'invite':{'tell me more','go on',"i'm listening",'i am listening'},
 'empathy':{'that sounds tough',"i'm sorry to hear that",'i am sorry to hear that'},
}
ALLOWED=set().union(*PHRASES.values())
def gate(text,previous=''):
 raw=str(text or '');s=unicodedata.normalize('NFKC',raw).replace('’',"'").strip()
 if not s:return False,'empty'
 if len(s)>240 or '\n' in s or '\r' in s:return False,'format_or_length'
 if re.search(r'\d|https?://|@|\b(?:user|assistant|jarvis|system)\s*:',s,re.I):return False,'factual_or_role_marker'
 words=re.findall(r"[a-z']+",s.lower())
 if len(words)>45:return False,'too_long'
 for n in [2,3,4]:
  grams=[tuple(words[i:i+n]) for i in range(len(words)-n+1)]
  if len(grams)!=len(set(grams)):return False,'repetition'
 if previous and s.casefold()==previous.strip().casefold():return False,'previous_reply_repeated'
 clauses=[x.strip().lower() for x in re.split(r'[.!?]+',s) if x.strip()]
 if not 1<=len(clauses)<=3 or any(x not in ALLOWED for x in clauses):return False,'unsupported_claim_or_unrecognized_text'
 if len(set(clauses))!=len(clauses):return False,'repeated_clause'
 return True,'bounded_nonfactual_grammar'
