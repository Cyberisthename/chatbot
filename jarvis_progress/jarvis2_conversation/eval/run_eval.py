#!/usr/bin/env python3
"""JARVIS-2 eval runner. usage: QFILE=<path> python3 eval/run_eval.py <outdir>  (fresh learned store per run)"""
import json, os, sys, time, statistics, hashlib
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from jarvis2.core import Jarvis2, trace_dict
OUT = os.path.join(HERE, sys.argv[1]); os.makedirs(OUT, exist_ok=True)
QF = os.environ["QFILE"]
qs = [json.loads(l) for l in open(QF)]
qsha = hashlib.sha256(open(QF, "rb").read()).hexdigest()
LP = os.path.join(OUT, "learned_facts.jsonl")
if os.path.exists(LP): os.remove(LP)
j = Jarvis2(shadow_n11=True, log_dir=os.path.join(OUT, "logs"), learned_path=LP)
rows, sess = [], None
for q in qs:
    if q["session"] != sess:
        sess = q["session"]; j.new_session()
    t = j.chat(q["utterance"]); tr = trace_dict(t); act = tr["act"]
    resp = t.response.lower()
    gold_hit = any(g.lower() in resp for g in q["gold_any"]) if q["gold_any"] else True
    need = bool(q["gold_any"]) and act in ("answer", "chitchat")
    correct = act in q["ok_acts"] and (gold_hit if need else True)
    rows.append({**q, "response": t.response, "act": act, "status": t.status, "decided_by": t.decided_by, "correct": correct,
                 "confident_wrong": act == "answer" and not correct, "latency_ms": t.latency_ms,
                 "n11_ms": sum(c["latency_ms"] for c in tr["calls"] if c["module"] == "N11.shadow"),
                 "modules": tr["modules_called"], "errors": [f'{c["module"]}: {c["error"]}' for c in tr["calls"] if not c["ok"]],
                 "corrections": t.corrections, "resolution_notes": t.resolution_notes, "shadow_n11": t.shadow_n11, "trace": tr})
with open(os.path.join(OUT, "traces.jsonl"), "w") as fh:
    for r in rows: fh.write(json.dumps(r, default=str) + "\n")
rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
tag = lambda k: [r for r in rows if k in r.get("tags", [])]
n = len(rows); ans = [r for r in rows if r["act"] == "answer"]
lat = [r["latency_ms"] for r in rows]; live = [r["latency_ms"] - r["n11_ms"] for r in rows]
groups = {}
for r in rows:
    for tg in r.get("tags", []):
        if tg.startswith("para:"): groups.setdefault(tg, []).append(r)
vac = [g for g in groups.values() if all(x["act"] != "answer" for x in g)]
nonvac = [g for g in groups.values() if g not in vac]
sh = [r["shadow_n11"] for r in rows if r["shadow_n11"]]; sh_ok = [s for s in sh if s.get("ok")]
pct = lambda xs, p: round(sorted(xs)[max(0, int(p * len(xs)) - 1)], 1)
S = {"questions_sha256": qsha, "n": n, "accuracy": rate([r["correct"] for r in rows]),
     "coverage_answer_rate": rate([r["act"] == "answer" for r in rows]), "answered": len(ans),
     "confident_wrong_n": sum(r["confident_wrong"] for r in rows), "confident_wrong_rate_answered": rate([r["confident_wrong"] for r in ans]),
     "confident_wrong_rate_all": rate([r["confident_wrong"] for r in rows]),
     "entity_reference_accuracy": rate([r["correct"] for r in tag("entity_ref")]), "entity_reference_n": len(tag("entity_ref")),
     "typo_accuracy": rate([r["correct"] for r in tag("typo")]), "typo_n": len(tag("typo")),
     "reversed_trap_accuracy": rate([r["correct"] for r in tag("reversed")]), "reversed_n": len(tag("reversed")),
     "history_accuracy": rate([r["correct"] for r in tag("history")]), "history_n": len(tag("history")),
     "teach_ack_accuracy": rate([r["correct"] for r in tag("teach")]), "recall_accuracy": rate([r["correct"] for r in tag("recall")]),
     "no_learn_respected": rate([r["act"] != "learn" for r in tag("no_learn")]),
     "spurious_learn_n": sum(r["act"] == "learn" and "learn" not in r["ok_acts"] for r in rows),
     "paraphrase_groups": len(groups), "paraphrase_consistency_nonvacuous": rate([all(x["correct"] for x in g) for g in nonvac]),
     "paraphrase_vacuous_groups": len(vac),
     "latency_ms": {"mean": round(statistics.mean(lat), 1), "p50": round(statistics.median(lat), 1), "p95": pct(lat, .95), "max": round(max(lat), 1),
                    "live_excl_N11_mean": round(statistics.mean(live), 1), "live_excl_N11_p95": pct(live, .95)},
     "exceptions": sum(bool(r["errors"]) for r in rows),
     "acts": {}, "decided_by": {}, "by_category": {},
     "n11_shadow": {"ok": len(sh_ok), "errors": len(sh) - len(sh_ok), "act_agree": rate([s["act_agree"] for s in sh_ok]),
                    "used_for_decision": sum(bool(s.get("used_for_decision")) for s in sh)},
     "learned_records_written": sum(1 for _ in open(LP)) if os.path.exists(LP) else 0}
for r in rows:
    S["acts"][r["act"]] = S["acts"].get(r["act"], 0) + 1
    k = (r["decided_by"] or "-").split("(")[0]; S["decided_by"][k] = S["decided_by"].get(k, 0) + 1
    c = S["by_category"].setdefault(r["category"], [0, 0]); c[0] += 1; c[1] += r["correct"]
S["failed"] = [{"id": r["id"], "u": r["utterance"], "ok_acts": r["ok_acts"], "gold": r["gold_any"], "act": r["act"], "cw": r["confident_wrong"], "resp": r["response"][:220]} for r in rows if not r["correct"]]
json.dump(S, open(os.path.join(OUT, "scores.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in S.items() if k != "failed"}, indent=1, default=str))
print("FAILED", len(S["failed"]))
for f in S["failed"]: print(f" {f['id']} [{f['act']}{' CW' if f['cw'] else ''}] {f['u']!r} -> {f['resp'][:160]!r}")
