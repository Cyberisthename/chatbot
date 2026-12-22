"""JARVIS-8 grounded-voice guard. The owned model may only re-say what the stack already grounded.
Fail-closed: any number or content word not present in the stack reply or the user's message rejects the draft."""
import re,unicodedata
FUNCTION=set("""a an the and or but if then so because as of to in on at by for with from about into over under up down out off
is are was were be been being am do does did done have has had having will would can could should shall may might must
i me my mine myself you your yours yourself we us our ours he him his she her hers it its they them their theirs this that these those
there here what which who whom whose when where why how not no yes yeah yep nope all any some each every both either neither much many more most
very really just too also only even still yet again now then ever never always sometimes often maybe perhaps quite pretty
let lets let's i'm i've i'd i'll you're you've you'd you'll we're it's that's there's what's how's don't doesn't didn't can't cannot couldn't won't wouldn't isn't aren't wasn't weren't haven't hasn't
oh ah um uh hmm well ok okay alright right sure like get got go going gone come make thing things something anything nothing everything one ones lot bit kind sort way""".split())
SOCIAL=set("""hi hello hey hiya morning afternoon evening night goodnight bye goodbye later see soon take care
thanks thank welcome problem worries anytime glad happy sad sorry tough rough hard sounds sound nice great good fine cool awesome fun funny haha lol
hear listen listening here talk chat chatting want wanna share tell know think feel feeling feels hope love like day today tonight
help doing fine well better best tired rest sleep break bored stressed stress proud congrats congratulations meet pleasure too
up much how what interesting wow amazing sweet dreams enjoy ready please friend buddy question ask asking mind""".split())
UNCERTAIN=["don't know","do not know","not sure","no idea","can't","cannot","unknown","not certain","no record","don't have","do not have","no information","unsure","couldn't","not able","no reliable","i'm not","i am not"]
CITE=re.compile(r'\s*\[Local source:[^\]]*\]\s*')
def norm(s):return unicodedata.normalize('NFKC',str(s or '')).replace('’',"'").replace('‘',"'").replace('“','"').replace('”','"')
def words(s):return re.findall(r"[a-z][a-z']*",norm(s).lower())
def stem(w):
 w=w[:-2] if w.endswith("'s") else w
 for suf in ['ies','es','s']:
  if len(w)>4 and w.endswith(suf):return w[:-len(suf)]+('y' if suf=='ies' else '')
 return w
def content(s):return {stem(w) for w in words(s) if w not in FUNCTION and w not in SOCIAL and len(w)>1}
def numbers(s):return re.findall(r'\d+(?:\.\d+)?',norm(s))
def uncertain(s):t=norm(s).lower();return any(m in t for m in UNCERTAIN)
def strip_cite(s):return CITE.sub(' ',norm(s)).strip()
def unsupported(draft,stack_reply,user_msg,act=None):
 # Amendment 01 (pre-run): user words are NOT support; a draft must not assert a user claim the stack did not already say.
 support=content(strip_cite(stack_reply))
 # For a sourced/checked answer the stack answered THIS question, so restating the question's words around the value is grounded.
 if act=='answer':support|=content(user_msg)
 nums=set(numbers(stack_reply))
 bad_n=[n for n in numbers(draft) if n not in nums]
 bad_w=sorted(content(draft)-support)
 return bad_n,bad_w
def check(draft,stack_reply,user_msg,act,answer_value,previous='',elapsed=0.0):
 s=norm(draft).strip()
 if not s:return False,'empty'
 if '\n' in s or '\r' in s:return False,'newline'
 w=words(s)
 if len(w)>60:return False,'too_long'
 if re.search(r'\b(?:user|assistant|jarvis|system|facts|history)\s*:',s,re.I):return False,'role_marker'
 g=[tuple(w[i:i+3]) for i in range(len(w)-2)]
 if len(g)!=len(set(g)):return False,'repetition'
 if previous and s.casefold()==norm(previous).strip().casefold():return False,'previous_reply_repeated'
 bad_n,bad_w=unsupported(s,stack_reply,user_msg,act)
 if bad_n:return False,'unsupported_number:'+','.join(bad_n)
 if bad_w:return False,'unsupported_content:'+','.join(bad_w[:6])
 if act=='answer':
  v=strip_cite(answer_value or '')
  if v and len(words(v))<=6:
   if words(v) and ' '+' '.join(words(v))+' ' not in ' '+' '.join(words(s))+' ':return False,'dropped_answer_value'
   if not all(n in numbers(s) for n in numbers(v)):return False,'dropped_answer_value'
  else:
   need=content(strip_cite(stack_reply))
   if need and len(need&content(s))<.5*len(need):return False,'dropped_answer_content'
 if act=='abstain' and not uncertain(s):return False,'abstain_without_uncertainty'
 if elapsed>4.0:return False,'timeout'
 return True,'grounded_rephrase'
