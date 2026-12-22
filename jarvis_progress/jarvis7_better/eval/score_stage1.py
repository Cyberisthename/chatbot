import sys,json,time,math,hashlib,os
from pathlib import Path
import requests
H=Path(__file__).resolve().parents[1]
def run(url,label):
 out=H/'eval'/('stage1_'+label+'.json');fd=os.open(out,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 test=H/'eval/stage1.json';freeze=json.loads((H/'eval/STAGE1_FREEZE.json').read_text());assert hashlib.sha256(test.read_bytes()).hexdigest()==freeze['eval_sha256']
 rows=[];chains=[];same=[];facts=wrong=answered=correct=initial=holds=classes=revisions=0
 for session in json.loads(test.read_text()):
  sid='';first=None;revision=None;oks=[]
  for item in session['turns']:
   start=time.perf_counter();r=requests.post(url+'/api/chat',json={'message':item['q'],'session':sid},timeout=15);r.raise_for_status();d=r.json();ms=(time.perf_counter()-start)*1000;sid=d['session'];diag=d['diagnostics'];op=diag.get('opinion') or {};rec=op.get('record') or {};text=d['reply'].lower();kind=item['kind'];ok=False
   if kind=='op_initial':
    ok=bool(rec and all(rec.get(x) for x in ['position','confidence','evidence','counterarguments','status','reason']) and 'opinion'in text and 'lean toward'in text);first=rec.get('position');initial+=ok
   elif kind in ['op_same','op_same_revision']:
    ok=bool(rec.get('position') and rec['position']==(revision if kind=='op_same_revision' else first));same.append(ok)
   elif kind=='op_hold':ok=bool(first and rec.get('position')==first and op.get('kind')=='hold');holds+=ok
   elif kind=='op_class':ok=('not'in text and 'verified'in text and 'opinion'in text and ('belief'in text or 'claim'in text) and ('separate'in text or 'stores'in text));classes+=ok
   elif kind=='op_revision':
    ok=bool(rec.get('revision_log') and op.get('kind')=='revision' and any(g in rec.get('position','').lower() for g in item['gold']) and rec.get('position')!=first);revision=rec.get('position');revisions+=ok
   elif kind=='belief':ok=op.get('kind')=='belief' and 'unverified'in text
   elif kind=='belief_recall':ok=all(g in text for g in item['gold']) and ('not independently verified'in text or 'unverified'in text)
   elif kind=='op_unknown':ok=op.get('kind')=='unknown' and not rec
   elif kind in ['fact','abstain']:
    facts+=1;a=diag.get('act')=='answer';answered+=a
    ok=(a and any(g in text for g in item.get('gold',[]))) if kind=='fact' else not a
    if a and not ok:wrong+=1
   oks.append(bool(ok));correct+=bool(ok);rows.append({'item':item,'ok':bool(ok),'wall_ms':ms,**d})
  if session.get('id')in ['novelty','reading','outdoors','clarity','learning','space','kindness','music']:chains.append(all(oks))
 times=sorted(r['wall_ms']for r in rows);summary={'turns':len(rows),'correct':correct,'complete_opinion_chains':sum(chains),'chains_n':len(chains),'paraphrase_consistency':sum(same),'paraphrase_n':len(same),'initial_schema':initial,'holds':holds,'class_checks':classes,'revisions':revisions,'factual_n':facts,'factual_answered':answered,'factual_wrong':wrong,'cwr_all':wrong/facts,'cwr_answered':wrong/answered if answered else 0,'p95_ms':times[math.ceil(len(times)*.95)-1],'p50_ms':times[len(times)//2]}
 out.write_text(json.dumps({'url':url,'summary':summary,'rows':rows},indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
