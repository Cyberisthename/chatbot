"""JARVIS-2 learned-knowledge store (user-taught facts). Separate from frozen NEURON data and from
chat_rag/knowledge/uploaded_facts.jsonl. Every record: provenance=user_taught, verified=false.
Hook for later consumers (e.g. a future knowledge-acquisition project): read the JSONL; nothing
here is ever promoted to verified knowledge automatically."""
import json, os, re, time, uuid
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "knowledge" / "learned_facts.jsonl"
STOP = set("a an the of is was were are be been to in on at by for and or it its it's that this what who whom when where which how why did do does "
           "s me my i you your tell please jarvis so again anyway also".split())
SYN = {"called": "name", "named": "name", "names": "name", "mom": "mother", "dad": "father", "came": "fall", "come": "fall", "down": "",
       "fell": "fall", "falls": "fall", "discovered": "discover", "discovers": "discover", "invented": "invent", "invents": "invent",
       "dog's": "dog", "cat's": "cat", "started": "start", "begin": "start", "began": "start"}
HEDGE = re.compile(r"\b(i think|probably|maybe|might|perhaps|not sure|i guess|i bet|could be|possibly|what if|imagine|pretend|jk|just kidding|lol|lmao|hypothetically|suppose)\b", re.I)


def ctok(s):
    out = set()
    for t in re.findall(r"[a-z0-9']+", s.lower()):
        t = t.removesuffix("'s").strip("'")
        t = SYN.get(t, t)
        if t and t not in STOP:
            out.add(t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t)
    return out


class LearnedStore:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("J2_LEARNED") or DEFAULT)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.recs = []
        if self.path.exists():
            for l in self.path.read_text().splitlines():
                try:
                    self.recs.append(json.loads(l))
                except Exception:
                    pass

    def add(self, subject, value, statement, session, question=None, relation=None):
        r = {"id": uuid.uuid4().hex[:8], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "provenance": "user_taught", "verified": False,
             "subject": subject, "relation": relation, "value": value, "statement": statement, "question": question, "session": session}
        self.recs.append(r)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return r

    def lookup(self, q):
        qt = ctok(q)
        best, bs = None, 0
        for r in self.recs:
            st = ctok(r["subject"])
            if not st or not st <= qt:
                continue
            sc = len(st) + (1 if r.get("relation") and r["relation"] in qt else 0)
            if sc > bs:
                best, bs = r, sc
        return best

    def reversed_hit(self, q):
        """question asks '<rel> of VALUE' while the stored fact is '<rel> of SUBJECT = VALUE'."""
        ql = q.lower()
        for r in self.recs:
            m = re.match(r"(?:the )?(capital|president|king|queen|leader|ceo|author|inventor|founder|mother|father|son|daughter) of (.+)", r["subject"].lower())
            if m and re.search(rf"\b{m.group(1)} of (?:the )?{re.escape(str(r['value']).lower())}\b", ql):
                return r
        return None
