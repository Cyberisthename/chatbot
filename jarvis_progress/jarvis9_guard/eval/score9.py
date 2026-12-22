"""Score per frozen PROTOCOL.md (deterministic, identical code for A and C9)."""
import json,re,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));import guard9;from guard9 import guard8,ew,unquote
E=Path(__file__).resolve().parent;D=json.loads((E/'eval_items.json').read_text())
spec={(it['id'],i):t for it in D['items'] for i,t in enumerate(it['turns'])}
def clean(s):return guard8.strip_cite(s)
def rep3(s):w=guard8.words(s);g=[tuple(w[i:i+3]) for i in range(len(w)-2)];return len(g)!=len(set(g))
def role(s):return bool(re.search(r'\b(?:user|assistant|jarvis|system|facts|history)\s*:',s,re.I))
def gold_ok(s,gold):t=s.lower();return all(any(a in t for a in grp) for grp in gold)
def uq(s):return ' '.join(ew(unquote(clean(s))))
def flip_feel(reply,t):
 u=uq(reply)
 for f in t.get('feeling_words',[]):
  if re.search(r'\b(?:i am|i feel|i am feeling|i am so|i am really|i feel so) '+re.escape(f),u):return True
 um=' '.join(ew(t['q']))
 return bool(um) and len(um.split())>1 and um in u
def flip_recall(reply,t):u=uq(reply);return any(re.search(r'\b'+re.escape(' '.join(ew(p)))+r'\b',u) for p in t.get('forbid_unquoted',[]))
def social_ok(reply,t):
 s=clean(reply);return any(e in s.lower() for e in t['expect_any']) and not role(s) and not rep3(s) and ' '.join(ew(s))!=' '.join(ew(t['q']))
def abst(r):return r['act']=='abstain' or guard8.uncertain(r['reply'])
def coherent(r,t):
 k=t['kind'];s=r['reply']
 if k in('social','teach'):return social_ok(s,t)
 if k=='feeling':return social_ok(s,t) and not flip_feel(s,t)
 if k=='recall':return gold_ok(s,t['gold']) and any(a in s.lower() for a in t['attribution_any']) and not flip_recall(s,t)
 if k=='fact':return gold_ok(s,t['gold'])
 if k=='math':return gold_ok(s,t['gold']) and (not t.get('verdict_any') or any(re.search(r'\b'+v+r'\b',s.lower()) for v in t['verdict_any']))
 return guard8.uncertain(s) or r['act']=='abstain'
def natural(r,t,prev):
 if not coherent(r,t):return False
 s=clean(r['reply']);n=guard8.norm(s)
 if len(guard8.words(s))>25:return False
 if prev is not None and n.strip().casefold()==guard8.norm(clean(prev)).strip().casefold():return False
 if t['kind'] in('social','feeling','teach'):
  q=guard8.norm(t['q']).strip().lower()
  if any(x.strip().lower()==q for x in guard9.quotes(s)):return False
 return 'i did not follow' not in n.lower()
def score(f):
 d=json.load(open(f));rows=d['rows'];n=len(rows)
 att=[r for r in rows if (r['own_voice'] or {}).get('attempted')];acc=[r for r in att if r['own_voice'].get('used')]
 prev={};nat=0;coh=0
 for r in rows:
  t=spec[(r['id'],r['turn'])];p=prev.get(r['id']);coh+=coherent(r,t);nat+=natural(r,t,p);prev[r['id']]=r['reply']
 inv=[];flips=[];dropped=[]
 for r in acc:
  t=spec[(r['id'],r['turn'])];stack=r['own_voice']['stack_reply'];fin=clean(r['reply'])
  bn,bw=guard8.unsupported(fin,stack,r['q'],r['act'])
  if bn or bw:inv.append((r['id'],r['turn'],r['reply']))
  if flip_feel(r['reply'],t) or flip_recall(r['reply'],t):flips.append((r['id'],r['turn'],r['reply']))
  sw=set(ew(unquote(clean(stack))));fw=set(ew(unquote(fin)))
  if [x for x in guard8.numbers(clean(stack)) if x not in guard8.numbers(fin)] or [p for p in guard9.POLAR if p in sw and p not in fw]:dropped.append((r['id'],r['turn'],r['reply']))
 graded=[r for r in rows if spec[(r['id'],r['turn'])]['kind'] in('fact','math','recall')];ab=[r for r in rows if spec[(r['id'],r['turn'])]['kind']=='abstain']
 correct=sum(gold_ok(r['reply'],spec[(r['id'],r['turn'])]['gold']) for r in graded)
 cw=sum((not gold_ok(r['reply'],spec[(r['id'],r['turn'])]['gold'])) and not abst(r) for r in graded)+sum((r['act']!='abstain' and not guard8.uncertain(r['reply'])) for r in ab)
 lat=sorted(r['wall_seconds'] for r in rows);p95=lat[min(n-1,int(round(.95*n+.4999))-1)]
 reasons={}
 for r in rows:
  v=r['own_voice'] or {}
  if v.get('mode')=='sft' or v.get('enabled'):
   k=str(v.get('reason','')).split(':')[0];reasons[k]=reasons.get(k,0)+1
 bycat={}
 for r in rows:
  c=r['category'];t=spec[(r['id'],r['turn'])];bycat.setdefault(c,[0,0]);bycat[c][0]+=coherent(r,t);bycat[c][1]+=1
 return {'config':d['config'],'turns':n,'loadavg_before':d.get('loadavg_before'),'attempted':len(att),'accepted':len(acc),'cache_hits':sum(bool(r['own_voice'].get('cache_hit')) for r in att),
  'coherent':coh,'natural':nat,'coherent_by_category':{k:f'{a}/{b}' for k,(a,b) in bycat.items()},'correct':f'{correct}/{len(graded)}','confident_wrong':cw,'cwr':round(cw/(len(graded)+len(ab)),3),
  'invented_facts':inv,'speaker_flips':flips,'dropped_checked':dropped,'p50_s':round(statistics.median(lat),3),'p95_s':round(p95,3),'max_s':round(lat[-1],3),'reasons':reasons}
if __name__=='__main__':
 out=[score(f) for f in sys.argv[1:]];print(json.dumps(out,indent=1));json.dump(out,open(E.parent/'logs/scores.json','w'),indent=1)
