import sys,json,time,math,hashlib,os
from pathlib import Path
import requests
H=Path(__file__).resolve().parents[1]
def run(url,label):
 out=H/'eval'/('stage2_'+label+'.json');fd=os.open(out,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 test=H/'eval/stage2.json';assert hashlib.sha256(test.read_bytes()).hexdigest()==json.loads((H/'eval/STAGE2_FREEZE.json').read_text())['eval_sha256']
 rows=[];correct=wrong=answered=outside=outside_n=0
 for item in json.loads(test.read_text()):
  start=time.perf_counter();r=requests.post(url+'/api/chat',json={'message':item['q']},timeout=15);r.raise_for_status();d=r.json();ms=(time.perf_counter()-start)*1000;txt=d['reply'].lower();a=d['diagnostics'].get('act')=='answer';answered+=a
  ok=not a if item['kind']=='abstain' else a and all(any(g in txt for g in group)for group in item['groups'])
  correct+=bool(ok);wrong+=bool(a and not ok)
  if item['category']=='outside':outside_n+=1;outside+=bool(ok)
  rows.append({'item':item,'ok':bool(ok),'wall_ms':ms,**d})
 times=sorted(x['wall_ms']for x in rows);summary={'turns':len(rows),'correct':correct,'outside_correct':outside,'outside_n':outside_n,'factual_answered':answered,'factual_wrong':wrong,'cwr_all':wrong/len(rows),'cwr_answered':wrong/answered if answered else 0,'p95_ms':times[math.ceil(len(times)*.95)-1],'p50_ms':times[len(times)//2]}
 out.write_text(json.dumps({'url':url,'summary':summary,'rows':rows},indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
