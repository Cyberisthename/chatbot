"""Execute each code cell of local_fixture/preflight.ipynb in one shared namespace (like Jupyter), cell by cell."""
import json,sys
nb=json.load(open(sys.argv[1]));g={'__name__':'__main__'}
for i,c in enumerate(nb['cells']):
 if c['cell_type']!='code':continue
 print(f'--- cell {i}',flush=True);exec(compile(c['source'],f'<cell {i}>','exec'),g)
