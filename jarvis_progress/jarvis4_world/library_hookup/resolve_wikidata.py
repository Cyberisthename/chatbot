"""Bounded PUBLIC source ingestion, not answer-time API use; resolves existing claim labels only."""
import json,datetime,zoneinfo,hashlib,requests
from pathlib import Path
H=Path(__file__).resolve().parent;R=H/'knowledge/wikidata_labels';R.mkdir(exist_ok=True);ids=json.loads((H/'knowledge/unresolved_wikidata_labels.json').read_text());labels={};receipts=[]
for i in range(0,len(ids),45):
 batch=ids[i:i+45];params={'action':'wbgetentities','ids':'|'.join(batch),'props':'labels','languages':'en','format':'json'}
 try:
  r=requests.get('https://www.wikidata.org/w/api.php',params=params,headers={'User-Agent':'JarvisOfflineResearch/4-library-hookup (offline source snapshot)'},timeout=30);r.raise_for_status();data=r.json();p=R/f'labels_{i}.json';p.write_bytes(r.content);labels.update({k:e.get('labels',{}).get('en',{}).get('value') for k,e in data.get('entities',{}).items() if e.get('labels',{}).get('en')});receipts.append({'source':r.url,'license':'CC0-1.0','downloaded_at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'path':str(p.relative_to(H)),'bytes':len(r.content),'sha256':hashlib.sha256(r.content).hexdigest()})
 except Exception as e:receipts.append({'source':'https://www.wikidata.org/w/api.php','error':str(e)});print('Public label source unavailable',str(e),flush=True)
(R/'RECEIPTS.json').write_text(json.dumps(receipts,indent=2));(R/'labels.json').write_text(json.dumps(labels,ensure_ascii=False,indent=2));print('Resolved',len(labels),'of',len(ids))
# Re-create typed claims using the original claim snapshots plus downloaded names. Do not overwrite any frozen source.
old=H.parent/'knowledge/raw';entities={}
for p in old.glob('Q*.json'):entities.update(json.loads(p.read_text()).get('entities',{}))
labels.update({k:e.get('labels',{}).get('en',{}).get('value',k) for k,e in entities.items()});cards=[json.loads(l) for l in (H/'knowledge/typed_cards.jsonl').read_text().splitlines() if not json.loads(l)['id'].startswith('wd:')];n=0
for qid,e in entities.items():
 for prop,slot,typ in [('P36','capital','place'),('P37','language','language'),('P38','currency','currency'),('P569','birth date','date'),('P570','death date','date'),('P580','start date','date'),('P582','end date','date'),('P571','found date','date')]:
  sts=e.get('claims',{}).get(prop,[]);preferred=any(st.get('rank')=='preferred' for st in sts)
  for st in sts:
   if st.get('rank')=='deprecated' or preferred and st.get('rank')!='preferred':continue
   quals=st.get('qualifiers',{})
   if slot in ['capital','currency','language'] and 'P582'in quals:continue
   v=st.get('mainsnak',{}).get('datavalue',{}).get('value');value=None
   if isinstance(v,dict) and 'time'in v:value=v['time'].lstrip('+').split('T')[0]
   elif isinstance(v,dict) and v.get('id')in labels:value=labels[v['id']]
   if not value:continue
   subject=labels[qid];cards.append({'id':'wd:'+st.get('id',qid+prop),'subject':subject,'aliases':[subject]+[a['value'] for a in e.get('aliases',{}).get('en',[]) if len(a['value'])>3],'attribute':slot,'type':typ,'actual_type':typ,'value':value,'support':f'{subject} — {slot}: {value}. Wikidata statement {st.get("id")}; qualifiers retained.','source':'https://www.wikidata.org/wiki/'+qid,'license':'CC0-1.0','snapshot':e.get('modified'),'qualifiers':quals,'references':st.get('references',[]),'relation':'typed_claim','provenance':'sourced','trusted_match':True});n+=1
(H/'knowledge/typed_cards.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cards));print('Typed Wikidata cards',n,'total',len(cards))
