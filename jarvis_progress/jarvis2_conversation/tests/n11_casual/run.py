import json, os, sys, hashlib
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(H)))
from jarvis2.core import Jarvis2, FE
j = Jarvis2(shadow_n11=True, learned_path="/tmp/n11test_learned.jsonl")
items = [json.loads(l) for l in open(os.path.join(H, "items.jsonl"))]
res = {}
for arm in ("raw", "adapted"):
    rows = []
    for it in items:
        u = it["u"]
        if arm == "adapted":
            u, _ = j.repair.repair(u); u, _, _ = FE.normalize(u, j.lex)
        out, call = j.n11.interpret(u, [])
        r = call.response or {}
        a = r.get("answer")
        rows.append({**it, "input": u, "act": r.get("act"), "answer": a, "ok": bool(a) and it["gold"].lower() in str(a).lower(), "error": call.error})
    pairs = {}
    for r in rows: pairs.setdefault(r["pair"], []).append(r)
    vac = sum(all(x["answer"] is None for x in p) for p in pairs.values())
    nonvac = [p for p in pairs.values() if not all(x["answer"] is None for x in p)]
    cons = sum(all(x["ok"] for x in p) for p in nonvac)
    res[arm] = {"accuracy": round(sum(r["ok"] for r in rows) / len(rows), 3), "abstain_rate": round(sum(r["answer"] is None for r in rows) / len(rows), 3),
                "nonvacuous_pairs": len(nonvac), "vacuous_pairs": vac, "consistency_nonvacuous": round(cons / len(nonvac), 3) if nonvac else None, "rows": rows}
a = res["adapted"]
res["PASS"] = a["accuracy"] >= 0.8 and (a["consistency_nonvacuous"] or 0) >= 0.8 and a["vacuous_pairs"] <= 1
res["items_sha256"] = hashlib.sha256(open(os.path.join(H, "items.jsonl"), "rb").read()).hexdigest()
json.dump(res, open(os.path.join(H, "result.json"), "w"), indent=1, default=str)
for arm in ("raw", "adapted"):
    print(arm, {k: v for k, v in res[arm].items() if k != "rows"})
print("PASS", res["PASS"])
for r in res["adapted"]["rows"]:
    print(" ", r["ok"], r["input"], "->", r["act"], r["answer"])
