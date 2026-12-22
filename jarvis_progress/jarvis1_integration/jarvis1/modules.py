"""Thin, read-only adapters onto the REAL NEURON implementations.

Nothing here re-implements NEURON logic. Each adapter imports the frozen module
and calls its existing entry point, recording request/response/latency.

  N4  memory   : chat_rag/shadow_eauto.py:ShadowEAuto.answer -> neuron4/run_neuron4.py Graph('E').answer
  BM25 evidence: chat_rag/pack_router.py:RoutedRetriever.search + chat_rag/reason_sort.py:reason_answer
  N7  reasoning: neuron7_compositional/system.py:HSRArm.answer  (corpus built via the existing
                 neuron11_understanding/adapters/n7_hsr.py:N7HSRAdapter, which wraps N7 read-only)
  N8  comms    : neuron8_callosum/system.py:answer('callosum', q, A, B)  (+ its fetch/Bus for
                 author requests). Loaded under module name 'n8_system' to avoid clashing with
                 N7's system.py.
  N11 shadow   : neuron11_understanding/engine/pipeline.py:run_a4  (shadow only; never decides)
  Dictionary   : chat_rag/dictionary_lookup.py:answer_define (WordNet)
"""
from __future__ import annotations
import importlib.util, json, sys, time, traceback
from pathlib import Path

from .state import ModuleCall

ROOT = Path("/workspace/jarvis")
CHAT = ROOT / "chat_rag"
N4 = ROOT / "neuron/neuron4"
N7 = ROOT / "neuron/neuron7_compositional"
N8 = ROOT / "neuron/neuron8_callosum"
N11 = ROOT / "neuron/neuron11_understanding"

for p in (CHAT, N11, N7):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _short(x, n=400):
    try:
        s = json.dumps(x, default=str)
    except Exception:
        s = str(x)
    return x if len(s) <= n else s[:n] + "…"


def timed(module, function, request, fn, *a, **kw):
    t = time.perf_counter()
    call = ModuleCall(module=module, function=function, request=request)
    try:
        out = fn(*a, **kw)
        call.response = out
        return out, call
    except Exception as e:  # never propagate into chat
        call.ok = False
        call.error = f"{type(e).__name__}: {e}"
        call.response = None
        call.traceback = traceback.format_exc(limit=3)
        return None, call
    finally:
        call.latency_ms = (time.perf_counter() - t) * 1000


class N4Memory:
    """NEURON-4 E-auto graph over the local knowledge cards (via existing shadow_eauto adapter)."""
    name = "N4.memory"

    def __init__(self):
        from shadow_eauto import ShadowEAuto
        self.se = ShadowEAuto.from_knowledge()

    def ask(self, question):
        out, call = timed(self.name, "chat_rag/shadow_eauto.py:ShadowEAuto.answer -> neuron4 Graph('E').answer",
                          {"question": question}, self.se.answer, question)
        return out, call


class BM25Evidence:
    """Production retriever (pack-routed BM25) + training-free evidence audit (reason_sort)."""
    name = "BM25.reason_sort"

    def __init__(self, k=3, max_chars=900):
        from chat import build_retriever
        from reason_sort import reason_answer
        self.r = build_retriever(k, max_chars, "routed")
        self._reason = reason_answer

    def search(self, q):
        hits, call = timed("BM25.retrieve", "chat_rag/pack_router.py:RoutedRetriever.search", {"query": q}, self.r.search, q)
        if call.ok:
            call.response = [{"id": h.get("id"), "source": h.get("source"), "score": round(h.get("score", 0), 2), "text": (h.get("text") or "")[:160]} for h in hits]
        return hits or [], call

    CURATED = {"novel", "upload", "fact_card", "pack_fact", "jarvis_notes", "wordnet"}

    def search_curated(self, q, k=3):
        """Same BM25 index, restricted to curated knowledge cards (uploads/notes/dictionary)."""
        def run():
            out = [h for h in self.r.mem.search(q, k=40) if h.get("source") in self.CURATED]
            return out[:k]
        hits, call = timed("BM25.retrieve", "chat_rag PackMemory.search (curated sources)", {"query": q, "sources": "curated"}, run)
        if call.ok:
            call.response = [{"id": h.get("id"), "source": h.get("source"), "score": round(h.get("score", 0), 2), "text": (h.get("text") or "")[:160]} for h in hits]
        return hits or [], call

    def reason(self, q, hits):
        out, call = timed(self.name, "chat_rag/reason_sort.py:reason_answer", {"question": q, "n_hits": len(hits)}, self._reason, q, hits)
        if call.ok:
            call.response = {k: out.get(k) for k in ("answer", "decision", "abstain", "support", "trace")}
        return out, call


class Dictionary:
    name = "WordNet"

    def __init__(self):
        from dictionary_lookup import answer_define, lookup
        self._def = answer_define
        self._lookup = lookup

    def define(self, word):
        out, call = timed(self.name, "chat_rag/dictionary_lookup.py:lookup", {"word": word}, self._lookup, word, 3)
        return out, call


class N7Reasoner:
    """NEURON-7 HSR. Corpus = the same cards/facts N7 (and N11's read-only adapter) use."""
    name = "N7.hsr"

    def __init__(self):
        from adapters.n7_hsr import N7HSRAdapter  # neuron11 read-only wrapper over N7 system.py
        self.ad = N7HSRAdapter()
        self.corpus = self.ad.corpus
        self.facts = self.ad.facts
        self.slots = sorted({f["slot"] for f in self.facts})

    def answer(self, q):
        out, call = timed(self.name, "neuron7_compositional/system.py:HSRArm.answer", q, self.ad.answer, q)
        if call.ok:
            call.response = {k: out.get(k) for k in ("answer", "confidence", "decision", "deps", "n_hypotheses", "counterfactuals")}
        return out, call

    def retrieve_cards(self, text, k=3):
        return self.corpus.retrieve(text, k=k)


def _load_n8():
    if str(N8) not in sys.path:
        sys.path.insert(0, str(N8))
    spec = importlib.util.spec_from_file_location("n8_system", N8 / "system.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class N8Comm:
    """NEURON-8 callosum bus. A = reasoner's local working view (facts from top-k cards for the
    utterance); B = the memory store held behind the bus. N8 moves only requested slots
    (<=4 evidence packets) instead of dumping B into the reasoner's context."""
    name = "N8.callosum"

    def __init__(self, facts):
        self.m = _load_n8()
        self.facts = facts

    def partition(self, card_ids):
        cs = set(card_ids)
        A = [f for f in self.facts if f["card"] in cs]
        B = [f for f in self.facts if f["card"] not in cs]
        return A, B

    def answer(self, q, card_ids):
        A, B = self.partition(card_ids)
        req = {"query": q, "A_cards": list(card_ids), "A_facts": len(A), "B_facts_behind_bus": len(B)}

        def run():
            r, msgs, ne, nc = self.m.answer("callosum", q, A, B)
            return {"result": r, "messages": msgs, "evidence_packets": ne, "control_packets": nc}

        out, call = timed(self.name, "neuron8_callosum/system.py:answer('callosum', q, A, B)", req, run)
        if call.ok:
            r = out["result"]
            call.response = {
                "answer": r.get("answer"), "confidence": r.get("confidence"), "decision": r.get("decision"), "deps": r.get("deps"),
                "evidence_packets": out["evidence_packets"], "control_packets": out["control_packets"],
                "messages": [_msg_summary(m) for m in out["messages"]],
                "bytes_moved": sum(len(json.dumps(m, default=str)) for m in out["messages"]),
                "bytes_if_dumped_B": len(json.dumps(B, default=str)),
            }
        return out, call

    def request_author_works(self, author, exclude_slot=None):
        """Targeted N8 request: works by an author, via N8's own fetch()+Bus.send()."""
        def run():
            bus = self.m.Bus(self.facts)
            req = {"slots": [], "author": author, "exclude_slot": exclude_slot}
            bus.control("HSR", "retrieval", req)
            got = bus.send(self.m.fetch(self.facts, req))
            return {"facts": got, "messages": bus.messages}
        out, call = timed(self.name, "neuron8_callosum/system.py:Bus.control+fetch+Bus.send", {"author": author, "exclude_slot": exclude_slot}, run)
        if call.ok:
            call.response = {"messages": [_msg_summary(m) for m in out["messages"]], "n_facts": len(out["facts"])}
        return out, call


def _msg_summary(m):
    p = m.get("payload")
    if m.get("type") == "evidence" and isinstance(p, dict):
        p = {"id": p.get("id"), "slot": p.get("slot"), "value": p.get("value"), "card": p.get("card"), "weak": p.get("weak")}
    elif isinstance(p, dict):
        p = {k: v for k, v in p.items() if k in ("answer", "confidence", "needs", "veto", "reasons", "request", "slots", "author", "decision")}
    return {"type": m.get("type"), "from": m.get("from"), "to": m.get("to"), "payload": p}


class N11Shadow:
    """NEURON-11 A4 pipeline in SHADOW mode only. Output is logged and compared, never used."""
    name = "N11.shadow"

    def __init__(self, n7: N7Reasoner):
        from engine.pipeline import run_a4
        from engine.context import CardIndex
        self.run_a4 = run_a4
        self.ad = n7.ad
        self.gaz = self.ad.gazetteer()
        self.card_index = CardIndex(self.ad.cards)

    def interpret(self, raw, context_turns):
        out, call = timed(self.name, "neuron11_understanding/engine/pipeline.py:run_a4", {"raw": raw, "n_context_turns": len(context_turns)},
                          self.run_a4, raw, context_turns, self.ad, self.gaz, self.card_index)
        if call.ok:
            sm = out.get("sm") or {}
            call.response = {
                "act": out["plan"].get("act"), "answer": out["plan"].get("answer"),
                "clarify_target": out["plan"].get("clarify_target"),
                "intents": [i.get("intent") if isinstance(i, dict) else i for i in (sm.get("intents") or [])][:4],
                "n_interpretations": len(sm.get("interpretations") or []),
                "unknowns": [u for ip in (sm.get("interpretations") or [])[:2] for u in (ip.get("unknown") or [])][:4],
                "validator": (out.get("validator") or {}).get("outcome"),
                "handoff_query": {k: v for k, v in (out.get("handoff_query") or {}).items() if k != "text"},
            }
        return out, call
