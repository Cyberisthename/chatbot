#!/usr/bin/env python3
"""Run the 100-item JARVIS-1 conversational eval for real; writes traces.jsonl + scores.json."""
import json, os, sys, time, statistics, hashlib
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from jarvis1.orchestrator import Jarvis, trace_dict

OUT = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "run_final")
os.makedirs(OUT, exist_ok=True)
QF = os.environ.get("QFILE", "questions.jsonl")
qs = [json.loads(l) for l in open(os.path.join(HERE, QF))]
qsha = hashlib.sha256(open(os.path.join(HERE, QF), "rb").read()).hexdigest()

j = Jarvis(shadow_n11=True, log_dir=os.path.join(OUT, "logs"))
rows, sess = [], None
t_all = time.perf_counter()
for q in qs:
    if q["session"] != sess:
        sess = q["session"]; j.new_session()
    t = j.chat(q["utterance"])
    tr = trace_dict(t)
    act = tr["act"]
    resp = t.response.lower()
    gold_hit = any(g.lower() in resp for g in q["gold_any"]) if q["gold_any"] else True
    need_gold = bool(q["gold_any"]) and act in ("answer", "chitchat")
    correct = act in q["ok_acts"] and (gold_hit if need_gold else True)
    confident_wrong = act == "answer" and not correct
    mods = tr["modules_called"]
    n8 = [c for c in tr["calls"] if c["module"] == "N8.callosum" and c["ok"]]
    n8_ev = sum((c["response"] or {}).get("evidence_packets", 0) or 0 for c in n8 if "evidence_packets" in (c["response"] or {}))
    n8_req = any("author" in json.dumps(c["request"]) and "query" not in c["request"] for c in n8)
    errors = [f'{c["module"]}: {c["error"]}' for c in tr["calls"] if not c["ok"]]
    rows.append({**q, "response": t.response, "act": act, "status": t.status, "decided_by": t.decided_by, "intent": t.intent,
                 "correct": correct, "confident_wrong": confident_wrong, "gold_hit": gold_hit, "latency_ms": t.latency_ms,
                 "modules": mods, "n8_evidence_packets": n8_ev, "n8_author_request": n8_req, "errors": errors,
                 "corrections": t.corrections, "resolution_notes": t.resolution_notes, "shadow_n11": t.shadow_n11,
                 "fallbacks": t.fallbacks, "trace": tr})
elapsed = time.perf_counter() - t_all

with open(os.path.join(OUT, "traces.jsonl"), "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, default=str) + "\n")

def rate(xs):
    return round(sum(xs) / len(xs), 3) if xs else None
n = len(rows)
answered = [r for r in rows if r["act"] == "answer"]
lat = [r["latency_ms"] for r in rows]
lat_live = [r["latency_ms"] - sum(c["latency_ms"] for c in r["trace"]["calls"] if c["module"] == "N11.shadow") for r in rows]
cats = sorted({r["category"].split("/")[0] for r in rows})
know = [r for r in rows if any(m in r["modules"] for m in ("N8.callosum", "N7.hsr", "N4.memory", "BM25.reason_sort", "WordNet"))]
sh = [r["shadow_n11"] for r in rows if r["shadow_n11"]]
sh_ok = [s for s in sh if s.get("ok")]
sh_cmp = [s for s in sh_ok if s.get("answer_agree") is not None]
scores = {
    "questions_sha256": qsha, "n": n, "elapsed_s": round(elapsed, 2), "load": j.diag,
    "accuracy_overall": rate([r["correct"] for r in rows]),
    "answered": len(answered), "coverage": rate([r["act"] == "answer" for r in rows]),
    "confident_wrong_n": sum(r["confident_wrong"] for r in rows),
    "confident_wrong_rate_among_answered": rate([r["confident_wrong"] for r in answered]),
    "confident_wrong_rate_all": rate([r["confident_wrong"] for r in rows]),
    "failures_exceptions": sum(1 for r in rows if r["errors"]),
    "orchestrator_crashes": sum(1 for r in rows if r["intent"] == "error"),
    "latency_ms": {"mean": round(statistics.mean(lat), 1), "p50": round(statistics.median(lat), 1), "p95": round(sorted(lat)[int(0.95 * n) - 1], 1), "max": round(max(lat), 1),
                   "live_path_excl_N11_shadow_mean": round(statistics.mean(lat_live), 1), "live_p95": round(sorted(lat_live)[int(0.95 * n) - 1], 1)},
    "by_category": {c: {"n": len(g), "accuracy": rate([r["correct"] for r in g]), "cw": sum(r["confident_wrong"] for r in g)}
                    for c in cats for g in [[r for r in rows if r["category"].split("/")[0] == c]]},
    "by_tag": {}, "acts": {}, "decided_by": {},
    "module_participation": {
        "N8.callosum_invoked": sum("N8.callosum" in r["modules"] for r in rows),
        "N8_targeted_evidence_packets_gt0": sum(r["n8_evidence_packets"] > 0 for r in rows),
        "N8_author_requests": sum(r["n8_author_request"] for r in rows),
        "N7.hsr_direct_invoked": sum("N7.hsr" in r["modules"] for r in rows),
        "N4.memory_invoked": sum("N4.memory" in r["modules"] for r in rows),
        "BM25_reason_sort_invoked": sum("BM25.reason_sort" in r["modules"] for r in rows),
        "WordNet_invoked": sum("WordNet" in r["modules"] for r in rows),
        "N11_shadow_invoked": sum("N11.shadow" in r["modules"] for r in rows),
        "N11_shadow_ok": len(sh_ok), "N11_shadow_errors": len(sh) - len(sh_ok),
        "N11_act_agreement": rate([s["act_agree"] for s in sh_ok]),
        "N11_answer_agreement_when_both_answer": rate([s["answer_agree"] for s in sh_cmp]), "N11_answer_pairs": len(sh_cmp),
        "N11_used_for_decision": sum(bool(s.get("used_for_decision")) for s in sh),
        "knowledge_turns": len(know),
        "typo_corrected_turns": sum(bool(r["corrections"]) for r in rows),
        "reference_resolved_turns": sum(bool(r["resolution_notes"]) for r in rows),
    },
}
for r in rows:
    for tag in r["category"].split("/"):
        scores["by_tag"].setdefault(tag, []).append(r["correct"])
    scores["acts"][r["act"]] = scores["acts"].get(r["act"], 0) + 1
    k = (r["decided_by"] or "-").split("(")[0]
    scores["decided_by"][k] = scores["decided_by"].get(k, 0) + 1
scores["by_tag"] = {k: {"n": len(v), "accuracy": rate(v)} for k, v in scores["by_tag"].items()}
n8rows = [c for r in rows for c in r["trace"]["calls"] if c["module"] == "N8.callosum" and c["ok"] and "bytes_moved" in (c["response"] or {})]
if n8rows:
    scores["N8_bytes_moved_mean"] = round(statistics.mean(c["response"]["bytes_moved"] for c in n8rows))
    scores["N8_bytes_if_memory_dumped_mean"] = round(statistics.mean(c["response"]["bytes_if_dumped_B"] for c in n8rows))
scores["failed_items"] = [{"id": r["id"], "utterance": r["utterance"], "ok_acts": r["ok_acts"], "gold": r["gold_any"], "act": r["act"], "response": r["response"][:200], "cw": r["confident_wrong"]} for r in rows if not r["correct"]]
json.dump(scores, open(os.path.join(OUT, "scores.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in scores.items() if k not in ("failed_items", "by_tag", "load")}, indent=1, default=str))
print("FAILED:")
for f in scores["failed_items"]:
    print(f" {f['id']} [{f['act']}{' CW' if f['cw'] else ''}] {f['utterance']!r} -> {f['response'][:150]!r}")
