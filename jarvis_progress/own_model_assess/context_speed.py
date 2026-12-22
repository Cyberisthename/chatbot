import sys,time,json,torch
from pathlib import Path
sys.path.insert(0,'/workspace/jarvis_kaggle')
from model.transformer import JarvisTransformer
from model.bpe_tokenizer import BPETokenizer
O=Path('/workspace/jarvis/own_model_assess')
torch.set_num_threads(4);torch.set_num_interop_threads(1)
c=torch.load('/workspace/jarvis/checkpoints/medium_v3/best.pt',weights_only=True,map_location='cpu',mmap=True)
m=JarvisTransformer(vocab_size=c['meta']['vocab_size'],attn='plain',**c['meta']['arch']);m.load_state_dict(c['model']);m.eval()
t=BPETokenizer.load('/workspace/jarvis_kaggle/bundle_medium/tokenizer.json')
ids=t.encode('User: I had a long day at school.\nJARVIS: What happened?\nUser: We studied history and practiced a play.\n',add_eos=False)
rows=[]
with torch.inference_mode():
 for length in [32,128,384]:
  x=torch.tensor([(ids*((length//len(ids))+1))[:length]])
  start=time.perf_counter();m(x);prefill=time.perf_counter()-start
  torch.manual_seed(20261109);start=time.perf_counter();m.generate(x,max_new=16,temperature=.7,top_k=40);elapsed=time.perf_counter()-start
  row={'input_tokens':length,'generated_tokens':16,'threads':4,'prefill_seconds_single_forward':prefill,'seconds':elapsed,'tokens_per_second':16/elapsed,'kv_cache':False,'dtype':'float32'};rows.append(row);print(json.dumps(row),flush=True)
(O/'context_speed.json').write_text(json.dumps(rows,indent=2))
