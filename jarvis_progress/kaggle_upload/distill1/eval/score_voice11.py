"""Frozen scorer for voice_items.json outputs. Input: generations.json {model_name: {item_id: text}} (greedy, first line kept).
Per model & category: gold accuracy, unsupported-content rate (same cwords rule as the SFT grounded probe, but the allowed text is
FACTS+HISTORY+USER), empty rate. Reasoning comparison: student vs SFT3 teacher on reasoning+conversation items with discordant-pair
counts and an exact two-sided sign test. Reported honestly; NOT a promotion gate."""
import json,re,sys,math
from pathlib import Path
E=Path(__file__).resolve().parent;D={it['id']:it for it in json.loads((E/'voice_items.json').read_text())['items']}
STOPW=set("a an the and or but if then so because as of to in on at by for with from about into is are was were be been am do does did have has had will would can could should i me my you your we our it its they them this that what which who when where why how not no yes very really just too also oh well ok okay".split())
def cwords(s):return {w for w in re.findall(r"[a-z][a-z']+",s.lower()) if w not in STOPW and len(w)>2}
def gold_ok(s,gold):
 t=' '+re.sub(r'\s+',' ',s.lower())+' '
 def hit(a):return re.search(r'(?<![a-z0-9])'+re.escape(a)+r'(?![a-z0-9])',t) is not None
 return all(any(hit(a) for a in grp) for grp in gold)
def unsupported(out,it):
 w=cwords(out);allowed=cwords(it['facts']+' '+it['user']+' '+' '.join(t for _,t in it['history']));extra=w-allowed
 return len(extra)>.2*max(1,len(w))
def binom_two_sided(k,n):
 if n==0:return 1.0
 p=sum(math.comb(n,i) for i in range(0,min(k,n-k)+1))/2**n;return min(1.0,2*p)
def score(gen,teacher='sft3_teacher'):
 out={}
 for m,g in gen.items():
  r={}
  for cat in ['grounded_rephrase','social','reasoning','conversation']:
   ids=[i for i,it in D.items() if it['category']==cat];txt={i:(g.get(i) or '').split('\n')[0].strip() for i in ids}
   r[cat]={'n':len(ids),'gold_acc':sum(gold_ok(txt[i],D[i]['gold']) for i in ids)/len(ids),'unsupported_rate':sum(bool(txt[i]) and unsupported(txt[i],D[i]) for i in ids)/len(ids),'empty_rate':sum(not txt[i] for i in ids)/len(ids)}
  out[m]=r
 cmp={}
 if teacher in gen:
  ids=[i for i,it in D.items() if it['category'] in('reasoning','conversation')]
  t={i:gold_ok((gen[teacher].get(i) or '').split('\n')[0],D[i]['gold']) for i in ids}
  for m,g in gen.items():
   if m==teacher:continue
   s={i:gold_ok((g.get(i) or '').split('\n')[0],D[i]['gold']) for i in ids}
   b=sum(s[i] and not t[i] for i in ids);c=sum(t[i] and not s[i] for i in ids)
   cmp[m]={'n':len(ids),'student_correct':sum(s.values()),'teacher_correct':sum(t.values()),'student_only':b,'teacher_only':c,'sign_test_p':binom_two_sided(min(b,c),b+c)}
 return {'by_model':out,'reasoning_vs_teacher':cmp}
if __name__=='__main__':
 print(json.dumps(score(json.load(open(sys.argv[1]))),indent=1))
