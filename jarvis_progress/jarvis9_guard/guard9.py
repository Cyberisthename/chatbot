"""JARVIS-9 guard: guard8.check (unchanged, imported from frozen jarvis8) PLUS G1 filler, G2 lexical containment,
G3 speaker/person consistency, G4 must-preserve checked content. Rules exactly as in eval/PROTOCOL.md (frozen first)."""
import re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jarvis8_sft_voice'))
import guard8
from guard8 import norm,words,stem,strip_cite,FUNCTION,SOCIAL
CONTR={"i'm":"i am","i've":"i have","i'd":"i would","i'll":"i will","you're":"you are","you've":"you have","you'd":"you would","you'll":"you will",
"we're":"we are","we've":"we have","it's":"it is","that's":"that is","there's":"there is","what's":"what is","how's":"how is","let's":"let us",
"don't":"do not","doesn't":"does not","didn't":"did not","can't":"can not","cannot":"can not","couldn't":"could not","won't":"will not","wouldn't":"would not",
"isn't":"is not","aren't":"are not","wasn't":"was not","weren't":"were not","haven't":"have not","hasn't":"has not","shouldn't":"should not"}
PRON={'i','me','my','mine','myself','you','your','yours','yourself','we','us','our','ours'}
POLAR=['correct','incorrect','right','wrong','yes','no','not','never','matches']
HEDGE=['not independently verif','from you','you said']
QUOTE=re.compile(r'“[^”]*”|"[^"]*"')
def ew(s):
 out=[]
 for w in words(s):out.extend(CONTR.get(w,w).split())
 return out
def quotes(s):return [q[1:-1] for q in QUOTE.findall(norm(s).replace('“','"').replace('”','"'))] if s else []
def unquote(s):return QUOTE.sub(' " ',norm(s).replace('“','"').replace('”','"'))
def lex(s):return {stem(w) for w in words(s) if w not in FUNCTION}
def pron_pairs(ws):
 P=set()
 for i,w in enumerate(ws):
  if w in PRON:P.add((w,'R',ws[i+1]) if i+1<len(ws) else (w,'R','<END>'));P.add((w,'L',ws[i-1] if i>0 else '<BEG>'))
 return P
def speaker(draft,stack,user,act,answer_value):
 dq=quotes(draft);sq=quotes(stack)
 for q in dq:
  if not any(' '.join(ew(q)) in ' '.join(ew(x)) for x in sq):return 'quote_not_from_stack'
 dw=ew(unquote(draft));sw=ew(unquote(strip_cite(stack)))
 sp=pron_pairs(sw)
 for i,w in enumerate(dw):
  if w in PRON:
   need=(w,'R',dw[i+1]) if i+1<len(dw) else (w,'L',dw[i-1] if i>0 else '<BEG>')
   if need not in sp:return 'speaker_flip:'+w
 inside=set().union(*[lex(q) for q in sq]) if sq else set();outside=lex(' '.join(sw))
 only_q=(lex(' '.join(dw))&inside)-outside
 if only_q:return 'unattributed_user_words:'+','.join(sorted(only_q)[:4])
 uw=set(ew(user));dall=ew(draft)
 if dall and set(dall)<=uw:
  v=strip_cite(answer_value or '')
  if not(act=='answer' and v and all(x in dall for x in ew(v))):return 'echo_user'
 return None
def check(draft,stack_reply,user_msg,act,answer_value,previous=''):
 ok,why=guard8.check(draft,stack_reply,user_msg,act,answer_value,previous,0.0)
 if not ok:return False,'g8:'+why
 s=norm(draft).strip();stk=strip_cite(stack_reply)
 # G1 filler-only
 nf=[w for w in words(s) if w not in FUNCTION]
 if not nf or not (lex(s)&lex(stk)):return False,'filler_only'
 if s.endswith(':'):return False,'filler_only:colon'
 L=[c for c in s if c.isalpha()];LS=[c for c in stk if c.isalpha()]
 if L and sum(c.isupper() for c in L)/len(L)>.5 and not (LS and sum(c.isupper() for c in LS)/len(LS)>.5):return False,'filler_only:caps'
 # G2 lexical containment (content + social words)
 sup=lex(stk)|(lex(user_msg) if act=='answer' else set())
 extra=sorted(lex(s)-sup)
 if extra:return False,'not_contained:'+','.join(extra[:6])
 # G3 speaker / person consistency
 sp=speaker(s,stack_reply,user_msg,act,answer_value)
 if sp:return False,sp
 # G4 must-preserve checked content
 dnum=guard8.numbers(s)
 miss=[n for n in guard8.numbers(stk) if n not in dnum]
 if miss:return False,'dropped_number:'+','.join(miss)
 dw=set(ew(unquote(s)));sw=set(ew(unquote(stk)))
 mp=[p for p in POLAR if p in sw and p not in dw]
 if mp:return False,'dropped_polarity:'+','.join(mp)
 tl=' '.join(ew(stk));dl=' '.join(ew(s))
 if guard8.uncertain(stk) and not guard8.uncertain(s):return False,'dropped_uncertainty'
 for h in HEDGE:
  if h in tl and h not in dl:return False,'dropped_hedge:'+h
 need=guard8.content(stk)
 if len(need)>=2 and len(need&guard8.content(s))<.5*len(need):return False,'dropped_content'
 return True,'grounded_rephrase'
