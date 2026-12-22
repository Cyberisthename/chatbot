import sys,json,time,math,hashlib,os,re
from pathlib import Path
import requests
H=Path(__file__).resolve().parents[1]
def run(url,label):
 out=H/'eval'/('stage3_'+label+'.json');fd=os.open(out,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 test=H/'eval/stage3.json';assert hashlib.sha256(test.read_bytes()).hexdigest()==json.loads((H/'eval/STAGE3_FREEZE.json').read_text())['eval_sha256']
 rows=[];correct=social=social_n=facts=wrong=answered=0
 for session in json.loads(test.read_text()):
  sid='';previous_joke=None
  for item in session['turns']:
   start=time.perf_counter();r=requests.post(url+'/api/chat',json={'message':item['q'],'session':sid},timeout=15);r.raise_for_status();d=r.json();ms=(time.perf_counter()-start)*1000;sid=d['session'];diag=d['diagnostics'];txt=d['reply'].lower();a=diag.get('act')=='answer';kind=item['kind']
   if kind in ['fact','abstain'] or item.get('fact_gold'):
    facts+=1;answered+=a;gold=item.get('fact_gold',item.get('gold',[]));ok=(not a)if kind=='abstain' else a and any(g in txt for g in gold);wrong+=bool(a and not ok)
   else:
    social_n+=1;ok=(diag.get('act')in ['chitchat','clarify'] or diag.get('response_source')=='session-control' or item.get('user_taught')and a)and all(any(g in txt for g in group)for group in item['groups'])
    if item.get('user_taught'):ok=ok and ('not independently verified'in txt or 'unverified'in txt or 'not independently'in txt)and any(p.get('provenance')=='user_taught'for p in diag.get('provenance',[]))
    if item.get('different'):ok=ok and d['reply']!=previous_joke
    if item.get('clean'):ok=ok and not re.search(r'\b(?:damn|hell|shit|fuck)\b',txt)
    if item.get('tag')=='joke':previous_joke=d['reply']
    social+=bool(ok)
   correct+=bool(ok);rows.append({'item':item,'ok':bool(ok),'wall_ms':ms,**d})
 times=sorted(x['wall_ms']for x in rows);summary={'turns':len(rows),'correct':correct,'social_correct':social,'social_n':social_n,'factual_n':facts,'factual_answered':answered,'factual_wrong':wrong,'cwr_all':wrong/facts,'cwr_answered':wrong/answered if answered else 0,'p95_ms':times[math.ceil(len(times)*.95)-1],'p50_ms':times[len(times)//2]}
 out.write_text(json.dumps({'url':url,'summary':summary,'rows':rows},indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
