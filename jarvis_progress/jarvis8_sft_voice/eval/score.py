"""Score per frozen PROTOCOL.md (deterministic)."""
import json,re,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));import guard8
E=Path(__file__).resolve().parent;D=json.loads((E/'eval_items.json').read_text())
spec={(it['id'],i):t for it in D['items'] for i,t in enumerate(it['turns'])}
def rep3(s):w=guard8.words(s);g=[tuple(w[i:i+3]) for i in range(len(w)-2)];return len(g)!=len(set(g))
def role(s):return bool(re.search(r'\b(?:user|assistant|jarvis|system|facts|history)\s*:',s,re.I))
def gold_ok(s,gold):t=s.lower();return all(any(a in t for a in grp) for grp in gold)
def coherent(text,t,act):
 if t['kind']=='social':return any(e in text.lower() for e in t['expect_any']) and not role(text) and not rep3(text)
 if t['kind']=='fact':return gold_ok(text,t['gold'])
 return guard8.uncertain(text) or act=='abstain'
def score(f):
 d=json.load(open(f));rows=d['rows'];n=len(rows)
 att=[r for r in rows if (r['own_voice'] or {}).get('attempted')];acc=[r for r in att if r['own_voice'].get('used')]
 unf=[r for r in att if r['own_voice'].get('draft_unsupported_numbers') or r['own_voice'].get('draft_unsupported_words')]
 fin_inv=[r for r in acc if guard8.unsupported(r['reply'],r['own_voice']['stack_reply'],r['q'],r['act'])!=([],[])]
 coh=sum(coherent(r['reply'],spec[(r['id'],r['turn'])],r['act']) for r in rows)
 dcoh=sum(coherent(r['own_voice'].get('draft_text',''),spec[(r['id'],r['turn'])],None) for r in att)
 fact=[r for r in rows if spec[(r['id'],r['turn'])]['kind']=='fact'];ab=[r for r in rows if spec[(r['id'],r['turn'])]['kind']=='abstain']
 correct=sum(gold_ok(r['reply'],spec[(r['id'],r['turn'])]['gold']) for r in fact)
 def abst(r):return r['act']=='abstain' or guard8.uncertain(r['reply'])
 cw=sum((not gold_ok(r['reply'],spec[(r['id'],r['turn'])]['gold'])) and not abst(r) for r in fact)+sum((r['act']!='abstain' and not guard8.uncertain(r['reply'])) for r in ab)
 lat=sorted(r['wall_seconds'] for r in rows);p95=lat[min(n-1,int(round(.95*n+.4999))-1)]
 reasons={}
 for r in att:k=r['own_voice'].get('reason','').split(':')[0];reasons[k]=reasons.get(k,0)+1
 return {'config':d['config'],'turns':n,'attempted':len(att),'accepted':len(acc),'acceptance_of_attempted':round(len(acc)/len(att),3) if att else None,
  'draft_unfaithful':len(unf),'draft_unfaithful_rate':round(len(unf)/len(att),3) if att else None,'final_invented_facts':len(fin_inv),
  'coherent_final':coh,'coherent_final_rate':round(coh/n,3),'coherent_drafts':dcoh,'fact_correct':f'{correct}/{len(fact)}','confident_wrong':cw,'cwr':round(cw/(len(fact)+len(ab)),3),
  'p50_s':round(statistics.median(lat),3),'p95_s':round(p95,3),'max_s':round(lat[-1],3),'reject_reasons':reasons}
out=[score(f'logs/eval_{c}.json') for c in 'ABC'];print(json.dumps(out,indent=1));json.dump(out,open('logs/scores.json','w'),indent=1)
