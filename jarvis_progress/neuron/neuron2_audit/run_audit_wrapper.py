#!/usr/bin/env python3
"""NEURON-2 audit wrapper. Does not modify experiment logic.
Monkeypatches corpus skips + per-question logging. See DIFF_NOTES.md.
"""
from __future__ import annotations
import json, sys, copy, time, hashlib, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np

AUDIT = Path(__file__).resolve().parent
sys.path.insert(0, str(AUDIT))

import run_neuron2 as n2

EXTRA_SKIPS = ("/jarvis/neuron/frozen/", "/jarvis/neuron/neuron2_audit/")
ORIG_CORPUS = Path("/workspace/jarvis/neuron/neuron2/results/corpus_meta.json")
ORIG_ROWS = Path("/workspace/jarvis/neuron/neuron2/results/rows.json")
ORIG_SUMMARY = Path("/workspace/jarvis/neuron/neuron2/results/summary.json")
ORIG_INTERF = Path("/workspace/jarvis/neuron/neuron2/results/interference.json")

# --- monkeypatch list_source_files ---
_orig_list = n2.list_source_files
def list_source_files_safe():
    paths = _orig_list()
    out = []
    for p in paths:
        sp = str(p)
        if any(x in sp for x in EXTRA_SKIPS):
            continue
        out.append(p)
    return out
n2.list_source_files = list_source_files_safe

# Per-question log sink (filled during evaluate)
QUESTION_LOG = []  # list of dicts
CURRENT_CTX = {}   # seed, split, system


def evaluate_logging(sys_, questions):
    by = defaultdict(lambda: dict(n=0, correct=0, abstain=0, wrong=0, util=0.0))
    for qi, q in enumerate(questions):
        ans = sys_.answer(q)
        c, a, w, u = n2.score_answer(q["gold"], ans)
        # confidence proxy: systems return None/ABSTAIN as abstain; else confident
        if ans is None or n2.normalize_val(ans) == "ABSTAIN":
            conf = 0.0
            abstained = True
        else:
            conf = 1.0
            abstained = False
        QUESTION_LOG.append(dict(
            seed=CURRENT_CTX.get("seed"),
            split=CURRENT_CTX.get("split", "test"),
            system=sys_.name,
            q_index=qi,
            kind=q.get("kind"),
            text=q.get("text"),
            gold=q.get("gold"),
            gold_fact=q.get("gold_fact"),
            entity=q.get("entity"),
            attr=q.get("attr"),
            date=q.get("date"),
            source_memory=q.get("source_memory"),
            need_paths=q.get("need_paths"),
            hop=q.get("hop"),
            lex_overlap=q.get("lex_overlap"),
            answer=ans,
            confidence=conf,
            abstained=abstained,
            correct=bool(c),
            false_recall=bool(w),
            utility=u,
        ))
        for key in (q["kind"], "_all"):
            b = by[key]; b["n"] += 1; b["correct"] += c; b["abstain"] += a; b["wrong"] += w; b["util"] += u
    out = {}
    for k, b in by.items():
        n = max(1, b["n"])
        out[k] = dict(n=b["n"], acc=b["correct"]/n, abstain_rate=b["abstain"]/n,
                      false_recall=b["wrong"]/n, utility=b["util"]/n)
    return out

n2.evaluate = evaluate_logging


def dump_questions(tag: str):
    """Build corpus + questions for all seeds; return serializable structure."""
    conversations, memories, files = n2.build_corpus()
    facts = n2.attach_facts_to_memories(memories)
    nodes, edges = n2.build_graph(facts)
    meta = dict(n_files_dedup=len(conversations), n_memories=len(memories),
                n_facts=len(facts), n_edges=len(edges),
                files=[c["path"] for c in conversations],
                file_sha256s=sorted(c["sha256"] for c in conversations))
    all_q = []
    per_seed = {}
    for seed in n2.SEEDS:
        Q = n2.make_questions(facts, edges, memories, seed)
        train, dev, test = n2.split_questions(Q, seed)
        def ser(qs, split):
            rows = []
            for i, q in enumerate(qs):
                rows.append(dict(
                    seed=seed, split=split, q_index=i, kind=q.get("kind"),
                    text=q.get("text"), gold=q.get("gold"), gold_fact=q.get("gold_fact"),
                    entity=q.get("entity"), attr=q.get("attr"), date=q.get("date"),
                    source_memory=q.get("source_memory"),
                    need_paths=q.get("need_paths"),
                    source_files=q.get("need_paths"),
                    hop=q.get("hop"), lex_overlap=q.get("lex_overlap"),
                    cue=q.get("cue"), chain=q.get("chain"),
                ))
            return rows
        per_seed[seed] = dict(
            n_train=len(train), n_dev=len(dev), n_test=len(test),
            train=ser(train, "train"), dev=ser(dev, "dev"), test=ser(test, "test"),
        )
        all_q.extend(per_seed[seed]["test"])
    out = dict(tag=tag, corpus=meta, per_seed=per_seed)
    return out


def questions_fingerprint(dump):
    """Stable fingerprint of all test question texts per seed."""
    parts = []
    for seed in sorted(dump["per_seed"]):
        for q in dump["per_seed"][seed]["test"]:
            parts.append(f"{seed}|{q['kind']}|{q['text']}|{q['gold']}")
    blob = "\n".join(parts).encode()
    return hashlib.sha256(blob).hexdigest(), parts


def compare_corpus(meta):
    orig = json.loads(ORIG_CORPUS.read_text())
    report = dict(
        orig_n_files=orig["n_files_dedup"], new_n_files=meta["n_files_dedup"],
        orig_n_mem=orig["n_memories"], new_n_mem=meta["n_memories"],
        orig_n_facts=orig["n_facts"], new_n_facts=meta["n_facts"],
        orig_n_edges=orig["n_edges"], new_n_edges=meta["n_edges"],
        files_match=sorted(orig["files"]) == sorted(meta["files"]),
        only_orig=sorted(set(orig["files"]) - set(meta["files"]))[:20],
        only_new=sorted(set(meta["files"]) - set(orig["files"]))[:20],
    )
    report["ok"] = (report["files_match"] and report["orig_n_mem"] == report["new_n_mem"]
                    and report["orig_n_facts"] == report["new_n_facts"])
    return report


def run_full_experiment():
    """Call n2.main but intercept seed loop context via patched evaluate + wrapping main pieces.
    Easiest: patch n2.main's evaluate already done; also wrap build to set CURRENT_CTX.
    We reimplement the seed loop identically by calling main() after patching a thin hook.
    """
    global QUESTION_LOG, CURRENT_CTX
    QUESTION_LOG = []

    # Wrap build_systems path inside main by patching evaluate to know seed — we need seed in ctx.
    # Patch the for-seed loop by replacing main with instrumented copy of n2.main body.
    # Safest: monkeypatch evaluate caller by wrapping systems' usage — instead hook make_questions
    # to set seed, and evaluate already logs system.

    # Split labels are set on CURRENT_CTX before each evaluate() call below.
    # n2.evaluate is already evaluate_logging from module import time.
    t0 = time.time()
    conversations, memories, files = n2.build_corpus()
    facts = n2.attach_facts_to_memories(memories)
    nodes, edges = n2.build_graph(facts)
    chat_note = ("No real user chat/conversation logs found on the box; "
                 "each RESULTS/PREREG/audit markdown file is treated as one conversation.")
    meta_corpus = dict(n_files_dedup=len(conversations), n_memories=len(memories),
                       n_facts=len(facts), n_edges=len(edges), chat_logs=chat_note,
                       files=[c["path"] for c in conversations])
    (n2.OUT / "corpus_meta.json").write_text(json.dumps(meta_corpus, indent=1))
    (n2.OUT / "facts.json").write_text(json.dumps(facts, indent=1))

    rows, interference_rows, lex_stats = [], [], []
    questions_saved = {}

    for seed in n2.SEEDS:
        CURRENT_CTX["seed"] = seed
        Q = n2.make_questions(facts, edges, memories, seed)
        train_q, dev_q, test_q = n2.split_questions(Q, seed)
        questions_saved[seed] = dict(
            train=[{k: q.get(k) for k in ("kind","text","gold","gold_fact","entity","attr","date",
                                          "source_memory","need_paths","hop","lex_overlap","cue","chain")}
                   for q in train_q],
            dev=[{k: q.get(k) for k in ("kind","text","gold","gold_fact","entity","attr","date",
                                        "source_memory","need_paths","hop","lex_overlap","cue","chain")}
                 for q in dev_q],
            test=[{k: q.get(k) for k in ("kind","text","gold","gold_fact","entity","attr","date",
                                         "source_memory","need_paths","hop","lex_overlap","cue","chain")}
                  for q in test_q],
        )
        mem_blob = "\n".join(m["text"] for m in memories)
        leaked = [q["text"] for q in test_q if q["text"] in mem_blob]
        assert not leaked, f"leakage {leaked[:1]}"
        lex = [q["lex_overlap"] for q in test_q]
        lex_stats.append(dict(seed=seed, mean=float(np.mean(lex)), median=float(np.median(lex)),
                              p90=float(np.percentile(lex, 90)), n=len(lex)))

        systems = n2.build_systems(memories, facts, edges, train_q, seed, None)
        probe = (train_q or test_q)[:50]
        probe_reads = []
        for s in systems:
            s.read_bytes_total = 0; s.n_queries = 0
            for q in probe: s.retrieve(q)
            probe_reads.append(s.bytes_read_per_query())
            s.read_bytes_total = 0; s.n_queries = 0
        retrieve_cap = max(probe_reads) if probe_reads else None
        storage_cap = max(s.stored_bytes for s in systems)
        systems = n2.build_systems(memories, facts, edges, train_q, seed, retrieve_cap)
        n2.apply_storage_cap(systems, storage_cap)

        for s in systems:
            CURRENT_CTX["split"] = "dev"
            _ = n2.evaluate(s, dev_q)
            s.read_bytes_total = 0; s.n_queries = 0

        for s in systems:
            CURRENT_CTX["split"] = "test"
            t1 = time.time()
            res = n2.evaluate(s, test_q)
            ms = (time.time() - t1) * 1000 / max(1, len(test_q))
            flat = dict(seed=seed, system=s.name,
                        stored_bytes_native=s.stored_bytes - s.pad_bytes,  # ORIGINAL buggy formula
                        stored_bytes_capped=s.stored_bytes_capped, pad_bytes=s.pad_bytes,
                        stored_bytes_true_native=s.stored_bytes,  # audit-only extra field
                        retrieve_cap=retrieve_cap, storage_cap=storage_cap,
                        bytes_read_per_q=s.bytes_read_per_query(), ms_per_q=ms, n_test=len(test_q),
                        n_dev=len(dev_q), n_train=len(train_q))
            for k, v in res.items():
                for mk, mv in v.items(): flat[f"{k}_{mk}"] = mv
            rows.append(flat)
            print(json.dumps({k: flat[k] for k in ("seed","system","_all_acc","_all_utility",
                "_all_false_recall","multi_hop_3_acc","latest_acc","stored_bytes_native",
                "stored_bytes_true_native") if k in flat}), flush=True)

        extra = n2.make_interference(1000, seed, facts)
        mem2 = memories + extra
        systems2 = n2.build_systems(mem2, facts, edges, train_q, seed, retrieve_cap)
        for s in systems2:
            CURRENT_CTX["split"] = "test_interference"
            res = n2.evaluate(s, test_q)
            pre = next(r for r in rows if r["seed"] == seed and r["system"] == s.name)
            interference_rows.append(dict(
                seed=seed, system=s.name,
                pre_all_acc=pre["_all_acc"], post_all_acc=res["_all"]["acc"],
                delta_acc=res["_all"]["acc"] - pre["_all_acc"],
                pre_util=pre["_all_utility"], post_util=res["_all"]["utility"],
                delta_util=res["_all"]["utility"] - pre["_all_utility"],
                pre_exact=pre.get("exact_acc"),
                post_exact=res.get("exact", {}).get("acc"),
                delta_exact=(res.get("exact", {}).get("acc", 0) - (pre.get("exact_acc") or 0)),
                n_memories_after=len(mem2)))
            print(json.dumps(dict(seed=seed, system=s.name, phase="interference",
                                  delta_acc=interference_rows[-1]["delta_acc"],
                                  delta_util=interference_rows[-1]["delta_util"])), flush=True)

    (n2.OUT / "rows.json").write_text(json.dumps(rows, indent=1))
    (n2.OUT / "interference.json").write_text(json.dumps(interference_rows, indent=1))
    (n2.OUT / "lex_overlap.json").write_text(json.dumps(lex_stats, indent=1))
    (n2.OUT / "questions_by_seed.json").write_text(json.dumps(questions_saved, indent=1))
    (n2.OUT / "per_question.json").write_text(json.dumps(QUESTION_LOG, indent=1))

    # Aggregate like original
    names = sorted({r["system"] for r in rows}); agg = {}
    for n in names:
        rs = [r for r in rows if r["system"] == n]
        keys = [k for k, v in rs[0].items() if isinstance(v, (int, float)) and k != "seed"]
        agg[n] = {k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) for k in keys}

    def get(system, seed):
        return next(r for r in rows if r["system"] == system and r["seed"] == seed)

    h1_wins = sum(get("3_neuron_conn", s)["_all_utility"] >= get("2_rag_tfidf_svd", s)["_all_utility"] for s in n2.SEEDS)
    h1_fm = agg["3_neuron_conn"]["_all_false_recall"] <= agg["2_rag_tfidf_svd"]["_all_false_recall"] + 0.02
    H1 = "SUPPORTED" if h1_wins >= 4 and h1_fm else "NOT SUPPORTED"
    hop_conn = agg["3_neuron_conn"].get("multi_hop_3_acc", 0)
    hop_nocon = agg["4_neuron_nocon"].get("multi_hop_3_acc", 0)
    H2 = "SUPPORTED" if (hop_conn >= hop_nocon + 0.10) else "NOT SUPPORTED"
    h3_wins = sum(get("5_neuron_cam", s)["_all_utility"] >= get("6_neuron_cam_rand", s)["_all_utility"] for s in n2.SEEDS)
    H3 = "SUPPORTED" if h3_wins >= 4 else "NOT SUPPORTED"

    def ide(system, seed):
        return next(r for r in interference_rows if r["system"] == system and r["seed"] == seed)
    drops_conn = [ide("3_neuron_conn", s)["pre_all_acc"] - ide("3_neuron_conn", s)["post_all_acc"] for s in n2.SEEDS]
    drops_zstd = [ide("1_exact_zstd", s)["pre_all_acc"] - ide("1_exact_zstd", s)["post_all_acc"] for s in n2.SEEDS]
    H4 = "SUPPORTED" if (float(np.mean(drops_conn)) <= float(np.mean(drops_zstd)) + 0.05) else "NOT SUPPORTED"

    verdict = dict(
        H1=H1, H1_utility_wins=h1_wins, H1_false_recall_ok=bool(h1_fm),
        H2=H2, H2_hop_conn=hop_conn, H2_hop_nocon=hop_nocon,
        H3=H3, H3_utility_wins=h3_wins,
        H4=H4, H4_mean_drop_conn=float(np.mean(drops_conn)), H4_mean_drop_zstd=float(np.mean(drops_zstd)),
        lex_overlap_mean=float(np.mean([x["mean"] for x in lex_stats])),
        lex_overlap_median=float(np.mean([x["median"] for x in lex_stats])),
    )
    summary = dict(agg=agg, verdict=verdict, lex_stats=lex_stats, corpus=meta_corpus, runtime_s=time.time()-t0)
    (n2.OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    script_sha = n2.sha(Path(n2.__file__).read_bytes())
    (n2.OUT / "run_meta.json").write_text(json.dumps(dict(
        script_sha256=script_sha, seeds=n2.SEEDS,
        audit_wrapper=True,
        extra_skips=list(EXTRA_SKIPS),
        when_et=__import__("datetime").datetime.now(__import__("datetime").timezone(__import__("datetime").timedelta(hours=-5))).isoformat(),
        prereg="PREREG.md"), indent=1))
    return summary, rows, interference_rows


def main():
    print("=== AUDIT: script hash ===", n2.sha(Path(n2.__file__).read_bytes()), flush=True)
    print("=== AUDIT: question dump A ===", flush=True)
    dumpA = dump_questions("A")
    (AUDIT / "results" / "questions_dump_A.json").write_text(json.dumps(dumpA, indent=1))
    fpA, partsA = questions_fingerprint(dumpA)
    print("corpus compare A", compare_corpus(dumpA["corpus"]), flush=True)
    print("fpA", fpA, "n_test_questions", len(partsA), flush=True)

    print("=== AUDIT: question dump B ===", flush=True)
    dumpB = dump_questions("B")
    (AUDIT / "results" / "questions_dump_B.json").write_text(json.dumps(dumpB, indent=1))
    fpB, partsB = questions_fingerprint(dumpB)
    print("fpB", fpB, flush=True)
    q_identical = fpA == fpB and partsA == partsB
    print("questions identical across dumps:", q_identical, flush=True)
    (AUDIT / "results" / "question_identity.json").write_text(json.dumps(dict(
        fpA=fpA, fpB=fpB, identical=q_identical,
        corpus_A=compare_corpus(dumpA["corpus"]),
        corpus_B=compare_corpus(dumpB["corpus"]),
        n_test_total=len(partsA),
    ), indent=2))

    if not compare_corpus(dumpA["corpus"])["ok"]:
        print("WARNING: corpus mismatch with original — reproduction may differ", flush=True)

    print("=== AUDIT: full experiment ===", flush=True)
    summary, rows, interf = run_full_experiment()
    print("=== AUDIT: done runtime_s", summary["runtime_s"], flush=True)

if __name__ == "__main__":
    main()
