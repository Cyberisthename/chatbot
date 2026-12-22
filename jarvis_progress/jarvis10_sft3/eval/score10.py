"""Score with the frozen J9 rubric (score9.py imported unchanged) on the J10 items."""
import json,sys,importlib.util
from pathlib import Path
E=Path(__file__).resolve().parent
spec_=importlib.util.spec_from_file_location('score9','/workspace/jarvis/jarvis9_guard/eval/score9.py');s9=importlib.util.module_from_spec(spec_);spec_.loader.exec_module(s9)
D=json.loads((E/'eval_items.json').read_text());s9.spec={(it['id'],i):t for it in D['items'] for i,t in enumerate(it['turns'])}
out=[s9.score(f) for f in sys.argv[1:]];print(json.dumps(out,indent=1));json.dump(out,open(E.parent/'logs/scores.json','w'),indent=1)
