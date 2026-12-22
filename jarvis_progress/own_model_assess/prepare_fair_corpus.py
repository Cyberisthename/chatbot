import sys,json,hashlib,mmap,numpy as np
from pathlib import Path
sys.path.insert(0,'/workspace/jarvis_kaggle')
from model.bpe_tokenizer import BPETokenizer
O=Path('/workspace/jarvis/own_model_assess');src=O/'fair_eval_sources/taskmaster1_woz.json'
tok=BPETokenizer.load('/workspace/jarvis_kaggle/bundle/tokenizer.json')
a=json.loads(src.read_text());a.sort(key=lambda x:hashlib.sha256(('own-model-fair-v1:'+x['conversation_id']).encode()).hexdigest())
train_maps=[]
for name in ['bundle','bundle_medium']:
 p=Path('/workspace/jarvis_kaggle')/name/'train_tokens.npy'
 arr=np.load(p,mmap_mode='r');print('TRAIN_ARRAY',name,str(arr.dtype),arr.size,flush=True)
 f=p.open('rb');mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ);train_maps.append((name,f,mm,arr.dtype,arr.offset))
docs=[];rejected=[]
for dialog in a:
 lines=[];size=0
 for u in dialog['utterances']:
  s=u['text'].strip()
  if not s:continue
  if size+len(s)+1>4096:break
  lines.append(s);size+=len(s)+1
 text='\n'.join(lines);ids=tok.encode(text,add_eos=False)
 if len(ids)<128 or tok.decode(ids)!=text or tok.unk_id in ids:
  rejected.append({'id':dialog['conversation_id'],'reason':'short or tokenizer not lossless'});continue
 positions=sorted(set([0,max(0,len(ids)//3-16),max(0,2*len(ids)//3-16),max(0,len(ids)-32)]))
 overlaps=[]
 for name,f,mm,dtype,offset in train_maps:
  for pos in positions:
   pattern=np.array(ids[pos:pos+32],dtype=dtype).tobytes()
   found=mm.find(pattern,offset)
   while found>=0 and (found-offset)%dtype.itemsize:found=mm.find(pattern,found+1)
   if found>=0:overlaps.append({'bundle':name,'document_token_offset':pos,'train_token_offset':(found-offset)//dtype.itemsize})
 if overlaps:
  rejected.append({'id':dialog['conversation_id'],'reason':'32-token anchor overlaps training','overlaps':overlaps});continue
 row={'id':dialog['conversation_id'],'source':'Taskmaster-1 human Wizard-of-Oz dialogues','license':'CC-BY-4.0','text':text,'tokens':len(ids),'utf8_bytes':len(text.encode('utf-8')),'sha256':hashlib.sha256(text.encode()).hexdigest(),'anchor_positions':positions,'matching_train_anchors':0}
 docs.append(row)
 print('ACCEPT',len(docs),row['id'],len(ids),row['utf8_bytes'],flush=True)
 if len(docs)>=32:break
for name,f,mm,dtype,offset in train_maps:mm.close();f.close()
with (O/'fair_corpus.jsonl').open('w') as f:
 for d in docs:f.write(json.dumps(d,ensure_ascii=False)+'\n')
meta={'selection':'sha256 sort of own-model-fair-v1:<conversation_id>, first 32 accepted; first complete utterances within 4096 characters; raw utterances separated by newline; no model-generated content','source_path':str(src),'source_url':'https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-1-2019/woz-dialogs.json','source_sha256':hashlib.file_digest(src.open('rb'),'sha256').hexdigest(),'license':'CC-BY-4.0','docs':len(docs),'tokens':sum(d['tokens'] for d in docs),'utf8_bytes':sum(d['utf8_bytes'] for d in docs),'corpus_sha256':hashlib.file_digest((O/'fair_corpus.jsonl').open('rb'),'sha256').hexdigest(),'tokenizer_sha256':hashlib.file_digest(open('/workspace/jarvis_kaggle/bundle/tokenizer.json','rb'),'sha256').hexdigest(),'training_overlap_check':'four 32-token anchors per document scanned against complete base and medium training token arrays; no exact matches retained; this is a partial exact-overlap check, not proof of zero semantic/near-duplicate contamination','rejected':rejected,'future_use':'Seal these conversation IDs out of all later SFT and development training. This is an evaluation-only corpus.'}
(O/'fair_corpus_manifest.json').write_text(json.dumps(meta,indent=2))
print('DONE',json.dumps(meta),flush=True)
