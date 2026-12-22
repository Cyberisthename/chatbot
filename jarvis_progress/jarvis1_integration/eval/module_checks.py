#!/usr/bin/env python3
"""Step-3 independent verification: call the REAL N4/N7/N8 code (read-only) on their own frozen
datasets and compare with their frozen predictions. Writes only into jarvis1_integration/eval/."""
import json, sys, os, importlib.util
sys.dont_write_bytecode = True
R = "/workspace/jarvis/neuron"
out = {}
# N7: HSR arm on N7's own cards/facts/questions vs frozen run predictions
sys.path.insert(0, f"{R}/neuron7_compositional")
import system as n7
cards = json.load(open(f"{R}/neuron7_compositional/cards.json")); facts = json.load(open(f"{R}/neuron7_compositional/facts.json"))
qs = json.load(open(f"{R}/neuron7_compositional/questions.json"))
corpus = n7.Corpus(cards, facts); arm = n7.make_arm("hsr", corpus, 0)
def match(a, g):
    if a is None: return g == "ABSTAIN"
    try: return abs(float(a) - float(g)) <= 1e-6
    except Exception: return n7.norm(a) == n7.norm(g)
res = [match(arm.answer(q["query"])["answer"], q["gold"]) for q in qs]
summ7 = json.load(open(f"{R}/neuron7_compositional/summary.json"))
out["N7_hsr_rerun"] = {"n": len(qs), "correct": sum(res), "accuracy": sum(res) / len(qs)}
out["N7_frozen_summary_keys"] = list(summ7.keys())[:12]
def find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key: return v
            r = find(v, key)
            if r is not None: return r
    return None
out["N7_frozen_hsr_entry"] = find(summ7, "hsr")
# N8: callosum on its own partition vs frozen predictions.json
sys.path.insert(0, f"{R}/neuron8_callosum")
spec = importlib.util.spec_from_file_location("n8_system", f"{R}/neuron8_callosum/system.py"); n8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(n8)
P = f"{R}/neuron8_callosum"; q8 = json.load(open(f"{P}/questions.json")); f8 = json.load(open(f"{P}/facts.json")); part = json.load(open(f"{P}/partition.json"))
A = [f for f in f8 if part[f["card"]] == "A"]; B = [f for f in f8 if part[f["card"]] == "B"]
pred = json.load(open(f"{P}/predictions.json"))["callosum"]
same = 0
for q, p in zip(q8, pred):
    r, msgs, ne, nc = n8.answer("callosum", q["query"], A, B)
    same += (r["answer"] == p["answer"]) and (len(msgs) == len(p["messages"]))
out["N8_callosum_rerun_vs_frozen_predictions"] = {"n": len(q8), "identical_answer_and_message_count": same}
# N4: E-auto via shadow adapter on the jarvis_notes facts it was built for
sys.path.insert(0, "/workspace/jarvis/chat_rag")
from shadow_eauto import ShadowEAuto
se = ShadowEAuto.from_knowledge()
probe = [("What was NEURON-4's confident-wrong rate?", "0.064"), ("What is the capital of Zorblax?", "Quendara"), ("Who wrote Hamlet?", "William Shakespeare"),
         ("What was the chat_rag CAD accuracy?", "0.433"), ("What is shadow probe metric Kappa?", None), ("What is shadow probe metric Lambda?", None)]
out["N4_eauto_probe"] = [{"q": q, "expect": g, "got": se.answer(q)["answer"], "reason": se.answer(q)["reason"]} for q, g in probe]
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "module_checks.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:3000])
