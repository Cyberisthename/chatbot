"""JARVIS-2: Natural Conversation. Wraps JARVIS-1 (which wraps N8/N7/N4 live + N11 shadow).
Adds: licensed phrase typo repair, persistent entity focus (he/she/his/they/it/there), relation-
direction guards, verified history cards, careful book-pack extraction, a user-taught learning
store, and less stiff replies. NEURON modules and JARVIS-1 code are imported, never edited."""
from __future__ import annotations
import re, sys, time
from pathlib import Path

J1 = Path("/workspace/jarvis/jarvis1_integration")
if str(J1) not in sys.path:
    sys.path.insert(0, str(J1))
from jarvis1.orchestrator import Jarvis, norm, ctoks, trace_dict  # noqa: E402
from jarvis1 import frontend as FE  # noqa: E402
from jarvis1.state import KNOWN, UNKNOWN, FALSE, CONFLICT, UNCERTAIN, NA, ModuleCall  # noqa: E402
from .repair import PhraseRepair, short_title  # noqa: E402
from .history import History, GROUPS  # noqa: E402
from .learning import LearnedStore, HEDGE, ctok  # noqa: E402

QWORD = re.compile(r"^(?:(?:in|on|at|so|and|but|ok|okay|hey|yo|wait|um|uh|jarvis)[, ]+)*(who|whom|whose|what|whats|when|where|why|how|which|is|are|was|were|do|does|did|can|could|will|would|should|tell|define|whos)\b", re.I)
ACK = re.compile(r"^((lol|lmao|haha+|ok|okay|k|cool|nice|sure|alright|right|got it|hmm+|huh|oh|ah|yep|yeah|nope|wow|thanks|thank you|ty|bye|whatever)[\s!.,?]*){1,3}$", re.I)
INVITES = ["I don't have that in my notes yet. If you know, tell me and I'll remember it.",
           "That one's not in my notes, and I'd rather not guess. If you tell me the answer, I'll remember it for next time.",
           "I don't know that yet. Want to teach me? Just tell me and I'll keep it."]


def short_src(s):
    m = re.match(r"(.+?) — (.+?)(?: \(|,|$)", s)
    return f"{m.group(2)}, {m.group(1)}" if m else s


def cap(s):
    return s[:1].upper() + s[1:] if s else s


def second_person(s):
    s = re.sub(r"\bmy\b", "your", s, flags=re.I); s = re.sub(r"\bi am\b", "you are", s, flags=re.I)
    s = re.sub(r"\bmine\b", "yours", s, flags=re.I); return re.sub(r"\bi\b", "you", s, flags=re.I)


class Jarvis2(Jarvis):
    def __init__(self, shadow_n11=True, log_dir=None, learned_path=None, verbose=False):
        kw = {"log_dir": log_dir} if log_dir else {"log_dir": Path(__file__).resolve().parent.parent / "logs"}
        super().__init__(shadow_n11=shadow_n11, verbose=verbose, **kw)
        t = time.perf_counter()
        self.hist = History()
        self.learned = LearnedStore(learned_path)
        self.authors = sorted({f["value"] for f in self.author_slots if f["value"] not in ("United States",)}, key=len, reverse=True)
        titles = [short_title(f["slot"][10:]) for f in self.author_slots]
        phrases = titles + [a.lower() for a in self.authors] + self.hist.aliases
        for w in {w for p in phrases for w in re.findall(r"[a-z]+", p.lower()) if len(w) >= 3}:
            if w not in self.lex.card_vocab:
                self.lex.card_vocab.add(w); self.lex.vocab.add(w); self.lex.by_first[w[0]].append(w)
        self.repair = PhraseRepair(phrases, self.lex)
        for r in self.learned.recs:
            self._learn_vocab(r.get("statement", ""))
        self.capital_facts = [f for f in self.direct_facts if f["slot"].startswith(("capital of ", "ceo of ", "inventor of "))]
        self.diag["load_ms"]["J2"] = round((time.perf_counter() - t) * 1000, 1)
        self.diag["j2"] = {"history_cards": len(self.hist.cards), "learned_facts": len(self.learned.recs), "learned_path": str(self.learned.path)}

    # ------------------------------------------------------------------ turn
    def _turn(self, turn):
        raw = turn.user_raw
        fixed, pfix = self.repair.repair(raw.strip())
        st = self.state
        pend = st.focus.pop("pending_q", None)
        text, corr, _ = FE.normalize(fixed, self.lex)
        corrections = pfix + corr
        turn.normalized = text
        if self._teach(turn, text, pend, raw.strip()):
            turn.corrections = corrections
            return
        res, notes = self._resolve(text)
        turn.resolved, turn.resolution_notes = res, list(notes)
        turn.corrections = corrections
        isq = bool(QWORD.match(res.strip())) or res.strip().endswith("?")
        if isq and not FE.classify_smalltalk(res):
            if self._reversed_guard(turn, res) or self._did_write(turn, res) or self._history(turn, res) or self._recall(turn, res):
                st.focus["last_question"] = res
                return
        # delegate to JARVIS-1 with the repaired + resolved text
        turn.user_raw = res
        try:
            super()._turn(turn)
        finally:
            turn.user_raw = raw
        turn.corrections = corrections + [c for c in turn.corrections if c not in corrections]
        turn.resolution_notes = notes + [n for n in turn.resolution_notes if n not in notes]
        self._post(turn, res, isq)

    # ------------------------------------------------------------------ learning
    def _lemmas(self, w):
        out = {w}
        try:
            from nltk.corpus import wordnet as wn
            out |= set(wn._morphy(w, "v")) | {w}
        except Exception:
            pass
        return out

    def _learn_vocab(self, s):
        for w in re.findall(r"[a-z]+", s.lower()):
            if len(w) >= 3 and w not in self.lex.vocab:
                self.lex.card_vocab.add(w); self.lex.vocab.add(w); self.lex.by_first[w[0]].append(w)

    def _teach(self, turn, text, pend, raw):
        tl = text.lower().strip().rstrip(".!")
        rl = re.sub(r"\s+", " ", raw).strip().rstrip(".!")
        text = rl
        m = re.match(r"^(?:please |hey |ok |okay |jarvis,? )?(?:remember|note|fyi|for the record)(?: that|:)? (.+)$", tl) or re.match(r"^(.+?),? remember that\.?$", tl)
        if m and not re.match(r"^(do you remember|remember when)\b", tl):
            mr = re.match(r"^(?:please |hey |ok |okay |jarvis,? )?(?:remember|note|fyi|for the record)(?: that|:)? (.+)$", rl, re.I) or re.match(r"^(.+?),? remember that\.?$", rl, re.I)
            stmt = (mr or m).group(1).strip()
            if HEDGE.search(stmt):
                return self._say(turn, "learn_refused", "Sounds like you're not totally sure, so I won't save that as a fact. Tell me when you know for certain.", NA, act="chitchat")
            mm = re.match(r"(.+?) (?:is|are|was|were) (?:called |named )?(.+)", stmt)
            subj, val = (mm.group(1), mm.group(2)) if mm else (stmt, stmt)
            rec = self.learned.add(subj, val, stmt, self.state.session_id, relation=None); self._learn_vocab(stmt)
            turn.provenance = [{"module": "J2.learned", "record": rec["id"], "provenance": "user_taught"}]
            return self._say(turn, "learn", f"Got it — I'll remember that {second_person(stmt)}.", KNOWN, decided="J2.learned(store)", act="learn")
        if not pend or QWORD.match(tl) or tl.endswith("?") or ACK.match(tl) or len(tl.split()) < 2 or FE.classify_smalltalk(text):
            return False
        if HEDGE.search(tl):
            return self._say(turn, "learn_refused", "No worries — if you find out for sure, tell me and I'll remember it.", NA, decided="J2.learned(hedged, not saved)", act="chitchat")
        ptoks = ctok(pend["subject"])
        overlap = ptoks & ctok(tl)
        starts = re.match(r"^(it|that|he|she|they|the answer)\b", tl)
        mdid = re.match(r"^(.+?) (?:did(?: it| that)?|was the one|was|is)$", text.strip().rstrip(".!"), re.I)
        if pend["wh"] == "who" and mdid and not starts:
            val = mdid.group(1)
            stmt = re.sub(r"^(?:so |and )?who(?: was| is| did)?\s+", val + " ", pend["q"].strip().rstrip("?.! "), flags=re.I)
            rec = self.learned.add(pend["subject"], val, stmt, self.state.session_id, question=pend["q"], relation="who"); self._learn_vocab(stmt)
            turn.provenance = [{"module": "J2.learned", "record": rec["id"], "provenance": "user_taught", "verified": False}]
            return self._say(turn, "learn", f"Thanks — got it. I'll remember that {second_person(stmt)}.", KNOWN, decided="J2.learned(store)", act="learn")
        if not (starts or overlap or re.search(r"\b\d{3,4}\b", tl) or re.search(r"\bit\b", tl)):
            return False
        subj_np, subj_key = pend["subject"], pend["subject"]
        mv0 = re.match(r"^(?:it|that|he|she|they)\s+([a-z]+)\b", tl)
        if mv0:
            lem = self._lemmas(mv0.group(1))
            sw = pend["subject"].split()
            for k, w in enumerate(sw):
                if k > 0 and (self._lemmas(w.lower()) & lem):
                    subj_np = " ".join(sw[:k]); subj_key = " ".join(sw[:k] + sw[k + 1:]); break
        stmt = re.sub(r"^(?:it|that)\b", subj_np, text.strip().rstrip(".!"), count=1, flags=re.I)
        stmt = re.sub(r"\b(it)\b", pend["subject"], stmt, count=1, flags=re.I) if not starts and re.search(r"\bit\b", stmt, re.I) else stmt
        val = None
        mm = re.match(r"^(?:it|that|the answer)(?: is| was|'s)? (?:is |was )?(.+)$", tl)
        if mm and not re.match(r"^(fell|happened|started|began|ended)\b", mm.group(1)):
            val = mm.group(1)
        if val is None:
            yr = re.search(r"\b(\d{3,4}(?:\s*(?:bc|ad|b\.c\.))?)\b", tl)
            if pend["wh"] in ("when",) and yr:
                val = yr.group(1)
            elif pend["wh"] in ("who",):
                mv = re.match(r"^(.+?) (invented|discovered|wrote|made|built|founded|created|painted|led|won|did)\b", text.strip(), re.I)
                val = mv.group(1) if mv else text.strip()
            else:
                val = text.strip()
        rec = self.learned.add(subj_key, val, stmt, self.state.session_id, question=pend["q"], relation=pend["wh"]); self._learn_vocab(stmt)
        turn.provenance = [{"module": "J2.learned", "record": rec["id"], "provenance": "user_taught", "verified": False}]
        return self._say(turn, "learn", f"Thanks — got it. I'll remember that {second_person(stmt)}.", KNOWN, decided="J2.learned(store)", act="learn")

    def _recall(self, turn, q):
        r = self.learned.lookup(q)
        if not r:
            return False
        wh = (re.match(r"\s*(who|when|where|what)", q.lower()) or [None, None])[1]
        if wh == "when" and not re.search(r"\d", str(r["value"])):
            return False
        turn.provenance = [{"module": "J2.learned", "record": r["id"], "provenance": "user_taught", "verified": False, "ts": r["ts"]}]
        turn.intent = "recall"
        return self._say(turn, "recall", f"You told me {second_person(r['statement'])}. (That's from you — I haven't checked it against a source.)",
                         KNOWN, decided="J2.learned(user_taught)", answer=str(r["value"]), focus={"thing": r["subject"]})

    # ------------------------------------------------------------------ references
    def _person_in(self, s):
        sl = s.lower()
        for a in self.authors:
            if a.lower() in sl:
                return re.sub(r"^graf ", "", a)
        for p in sorted(self.hist.persons, key=len, reverse=True):
            if re.search(rf"\b{re.escape(p)}\b", sl):
                return p.title()
        return None

    def _resolve(self, text):
        f, notes, t = self.state.focus, [], text
        tl = t.lower()
        if re.search(r"\b(?:is|was) (?:that|he|she|this|it|they) (?:the same|the one)\b", tl):
            return t, notes  # JARVIS-1 handles same-author references against the focused work
        t = re.sub(r"^did (.+?) (?:also )?write anything else\b", r"what else did \1 write", t, flags=re.I)
        t = re.sub(r"\bwhat other (?:books|works|novels|stuff) (?:did|has) (.+?) (?:also )?(?:write|written)\b", r"what else did \1 write", t, flags=re.I)
        t = re.sub(r"^(?:are|were|is) (?:those|these|they|the two|both of those)(?: two)? (?:by|written by|from) the same (?:person|author|writer|guy)\b", "did the same person write both of those", t, flags=re.I)
        p = f.get("person")
        if p and re.search(r"\b(he|she|him|his|her|hers)\b", t, re.I):
            t2 = re.sub(r"\b(his|her)\b(?=\s+(?!own\b)[a-z])", p + "'s", t, flags=re.I) if re.search(r"\b(his|her)\s+[a-z]", t, re.I) else t
            t2 = re.sub(r"\b(he|she|him|her)\b", p, t2, flags=re.I)
            if t2 != t:
                notes.append(f"pronoun -> {p!r} (entity focus)"); t = t2
        g = f.get("group")
        if g and re.search(r"\b(they|them|their)\b", t, re.I) and not re.search(r"\b(both|those|these)\b", t, re.I):
            t2 = re.sub(r"\btheir\b", g + "'s", t, flags=re.I); t2 = re.sub(r"\b(they|them)\b", g, t2, flags=re.I)
            notes.append(f"they/them -> {g!r} (group focus)"); t = t2
        hs = f.get("hist_it")
        if hs and QWORD.match(t) and re.search(r"\b(it|there|that)\b\s*[?.!]*$|\b(it|there)\b", t, re.I) and not re.search(r"\b(is it|it is|it's) (a|an)? ?(joke|true|real)\b", t, re.I):
            t2 = re.sub(r"\b(it|there)\b", hs, t, flags=re.I)
            t2 = re.sub(r"\bthat\s*([?.!]*)$", hs + r"\1", t2, flags=re.I)
            if t2 != t:
                notes.append(f"it/there/that -> {hs!r} (event focus)"); t = t2
        return t, notes

    # ------------------------------------------------------------------ direction guards
    def _reversed_guard(self, turn, q):
        ql = q.lower()
        r = self.learned.reversed_hit(q)
        if r:
            return self._say(turn, "reversed_relation", f"I don't have that. You told me {second_person(r['statement'])} — that's the other direction, so I won't flip it around.", UNKNOWN, decided="J2.direction_guard(learned)", act="abstain")
        for f in self.capital_facts:
            rel = f["slot"].split(" of ")[0]
            val = norm(f["value"])
            if re.search(rf"\b{rel} of (?:the )?{re.escape(val)}\b", ql) and not any(g["slot"] == f"{rel} of {val}" for g in self.capital_facts):
                subj = f["slot"][len(rel) + 4:]
                turn.provenance = [{"module": "J2.direction_guard", "card": f["card"], "slot": f["slot"], "value": f["value"]}]
                return self._say(turn, "reversed_relation", f"I don't have a {rel} for {f['value']}. In my notes it's the other way round: {f['value']} is the {rel} of {subj.title()}.", UNKNOWN, decided="J2.direction_guard", act="abstain")
        return False

    def _did_write(self, turn, q):
        m = re.match(r"^(?:did|does|has) (.+?) (?:also |really )?(?:write|wrote|written) (.+?)(?: too| as well)?[?.!]*$", q.strip(), re.I)
        if not m or re.search(r"\bsame\b", q, re.I):
            return False
        person, work = m.group(1), m.group(2)
        ws = self._find_work(work)
        if not ws:
            return False
        w = ws[0][1]; a = self._author_of(norm(w))
        if not a:
            return False
        a = a[0]; pt = ctoks(person) - {"graf"}
        title = w if any(c.isupper() for c in w) else w.title()
        turn.provenance = [{"module": "N7.facts(author)", "card": a["card"], "slot": a["slot"], "value": a["value"]}]
        turn.intent = "fact:did_write"
        if pt and pt <= ctoks(a["value"]):
            return self._say(turn, turn.intent, f"Yes — {title} is by {a['value']} too.", KNOWN, decided="J2.did_write(N7 author facts)", answer="yes", focus={"work": title, "person": a["value"]})
        return self._say(turn, turn.intent, f"No — {title} is by {a['value']}.", FALSE, decided="J2.did_write(N7 author facts)", answer="no", focus={"work": title, "person": a["value"]})

    # ------------------------------------------------------------------ history
    def _history(self, turn, q):
        kind, c, info = self.hist.answer(q)
        call = ModuleCall("J2.history", "jarvis2/history.py:History.answer", {"q": q}, {"kind": kind, "card": c and c["id"], **info})
        if kind:
            turn.calls.append(call)
        if kind == "reversed":
            turn.provenance = [{"module": "J2.history", "card": c["id"], "quote": c["quote"], "source": c["source"]}]
            return self._say(turn, "reversed_relation", f"I don't have that. What I do have goes the other way: {c['value']} is the {c['relation'].replace('_', ' ')} of {c['subject'].title()} ({short_src(c['source'])}). If you know the answer, tell me and I'll remember it.",
                             UNKNOWN, decided="J2.direction_guard(history)", act="abstain", focus=self._hist_focus(c, q, answer=False))
        if kind == "known_subject":
            qp = next((m for m in info.get("mentions", []) if m in self.hist.persons), None)
            if qp:
                self.state.focus["person"] = qp.title()
            elif c is not None and c["subject"] not in self.hist.persons:
                self.state.focus["hist_it"] = c["subject"]
        if kind != "answer":
            return False
        v = c["value"]
        if c["relation"] == "desc":
            subj = c["subject"].title() if c["subject"] not in ("first roman emperor",) else c["subject"]
            lead = f"{subj} was {v}."
        else:
            lead = cap(v) + "."
        quote = c["quote"] if len(c["quote"]) <= 260 else c["quote"][:257] + "…"
        turn.provenance = [{"module": "J2.history", "card": c["id"], "quote": c["quote"], "source": c["source"], "provenance": c["provenance"]}]
        turn.intent = "history"
        return self._say(turn, "history", f"{lead} {short_src(c['source'])} puts it like this: “{quote}”", KNOWN, decided="J2.history(verified card)", answer=v, focus=self._hist_focus(c, q))

    def _hist_focus(self, c, q, answer=True):
        f = {}
        vp = self._person_in(c["value"]) if answer else None
        qp = next((m for m in self.hist.mentions(q.lower()) if m in self.hist.persons), None)
        if vp:
            f["person"] = vp
        elif qp:
            f["person"] = qp.title()
        elif c["subject"] in self.hist.persons:
            f["person"] = c["subject"].title()
        if c["subject"] not in self.hist.persons:
            f["hist_it"] = c["subject"]
        if c["subject"] in GROUPS or any(a in GROUPS for a in c["aliases"]):
            f["group"] = c["subject"]
        return f

    def _book_extract(self, turn, q):
        """careful extractive answer from the history/literature book packs: 'who was X' only, and only
        when a pack sentence defines X appositively ('X was a/an/the …' / 'X, the …')."""
        m = re.match(r"^(?:who|what) (?:was|were|is) (?:the )?([a-z][a-z .'\-]{2,40}?)\??$|^tell me about ([a-z][a-z .'\-]{2,40}?)\??$", q.lower().strip())
        if not m or not self.bm25:
            return False
        x = (m.group(1) or m.group(2)).strip()
        if len(x) < 4 or x in FE.FUNCTION:
            return False
        try:
            hits = [h for h in self.bm25.r.mem.search(q, k=40) if h.get("source") in ("history", "literature")]
        except Exception:
            return False
        X = re.escape(x)
        rx = re.compile(rf"(?:^|[.!?]\s+)([^.!?]{{0,60}}\b{X}\b(?:,| was| is)\s+(?:a|an|the)\s+[^.!?]{{12,180}}[.!?])", re.I)
        for h in hits[:12]:
            mm = rx.search(h.get("text") or "")
            if mm and re.search(rf"\b{X}\b", mm.group(1)) and re.search(rf"\b{X[:1].upper()}", mm.group(1)[:0] + mm.group(1)):
                sent = mm.group(1).strip()
                if not re.search(r"\b" + re.escape(x.split()[0].capitalize()), sent):
                    continue
                src = h.get("id", ""); book = h.get("title") or h.get("book") or h.get("source")
                turn.provenance = [{"module": "BM25.book_pack(extractive)", "chunk": src, "pack": h.get("source"), "support": sent}]
                turn.calls.append(ModuleCall("J2.book_extract", "BM25 PackMemory.search + appositive span", {"q": q}, {"chunk": src}))
                name = x.title()
                return self._say(turn, "book_extract", f"Here's what one of my books says about {name}: “{sent}” (book pack: {book}, chunk {src}). That's a quote, not a full biography.", KNOWN,
                                 decided="J2.book_extract(pack quote)", answer=sent, focus={"person": name})
        return False

    # ------------------------------------------------------------------ post-processing
    def _post(self, turn, q, isq):
        st = self.state
        r = turn.response or ""
        if turn.status == UNKNOWN and getattr(turn, "act", "") == "abstain" and not isq and "nothing about it in my local knowledge" in r:
            turn.response = "I can't check that against my notes. If it's a fact you want me to keep, say \"remember that …\" and I will."
        if turn.status == UNKNOWN and getattr(turn, "act", "") == "abstain" and isq:
            if self._book_extract(turn, q):
                return
            if r.startswith(("I don't know that one", "I don't have any works by")) or "nothing about it in my local knowledge" in r:
                base = INVITES[len(st.turns) % len(INVITES)]
                turn.response = (r.split(" — ")[0] + ". " if r.startswith("I don't have any works") else "") + base
            if not HEDGE.search(q):
                ql = re.sub(r"[?!.]+$", "", q.strip())
                wh = (re.match(r"\s*(who|when|where|what|which|how)", ql.lower()) or [None, "what"])[1]
                subj = re.sub(r"^(?:so |and |ok |but )?(?:who|whom|what|when|where|which|how)(?:'s| is| was| were| are| did| does| do| has)?\s+", "", ql, flags=re.I)
                subj = re.sub(r"^(?:the )?(?:year|date) (?:did |was )?", "", subj, flags=re.I)
                if re.match(r"^(?:so |and )?(?:when|where|how|why|what year) (?:did|does|do)\b", ql, re.I) and len(subj.split()) > 1:
                    subj = subj.rsplit(" ", 1)[0]
                st.focus["pending_q"] = {"q": q, "subject": subj, "wh": wh}
        # BM25/N4 answers: direction check (answer must not be the subject of a fact whose value is the asked entity)
        if turn.status == KNOWN and turn.decided_by in ("N4.memory", "BM25.reason_sort") and turn.answer:
            for f in self.capital_facts:
                rel = f["slot"].split(" of ")[0]
                if re.search(rf"\b{rel} of (?:the )?{re.escape(norm(f['value']))}\b", q.lower()) and norm(turn.answer) in f["slot"]:
                    turn.fallbacks.append(f"J2 direction guard rejected {turn.answer!r}")
                    self._say(turn, "reversed_relation", f"I don't have a {rel} for {f['value']} — my notes only say {f['value']} is the {rel} of {f['slot'][len(rel)+4:].title()}.", UNKNOWN, decided="J2.direction_guard", act="abstain")
                    return
        # entity focus from whatever answered (any path)
        if turn.status in (KNOWN, FALSE) and getattr(turn, "act", "") == "answer":
            p = self._person_in(turn.response) or self._person_in(q)
            if p:
                st.focus["person"] = p
                turn.focus = dict(st.focus)
        turn.response = self._natural(turn.response)

    def _natural(self, r):
        r = re.sub(r"^(.+?) — that's the (.+?) I have stored for (.+?)\.$", r"\1 (that's the \2 my notes have for \3).", r)
        r = r.replace("I'm JARVIS — a local assistant.", "I'm JARVIS.")
        r = r.replace("(that's what my notes have)", "— at least, that's what's in my notes")
        r = re.sub(r"graf Leo Tolstoy", "Leo Tolstoy", r)
        r = r.replace("War And Peace. Graf Leo Tolstoy Wrote War And Peace", "War and Peace").replace("War and Peace. graf Leo Tolstoy wrote War and Peace", "War and Peace")
        r = re.sub(r"(?<=[A-Za-z]) (And|Of|The|In|On|A|An|Or|To|For)(?= [A-Z])", lambda m: " " + m.group(1).lower(), r)
        return r

    def _smalltalk(self, turn, kind):
        out = super()._smalltalk(turn, kind)
        if kind == "identity":
            turn.response = ("I'm JARVIS. I answer from my notes, a few history and literature books, and a dictionary — and if I don't know something, "
                             "you can teach me and I'll remember it.")
        return out

    def _shadow(self, turn):
        # N11 casual-language adapter: hand N11 the repaired + reference-resolved text instead of the raw string.
        raw = turn.user_raw
        turn.user_raw = turn.resolved or turn.normalized or raw
        try:
            super()._shadow(turn)
        except Exception as e:  # N11 shadow must never break a live turn
            turn.shadow_n11 = {"ok": False, "error": f"{type(e).__name__}: {e}", "used_for_decision": False}
            turn.fallbacks.append("N11 shadow crashed; ignored")
        finally:
            turn.user_raw = raw
        if turn.shadow_n11:
            turn.shadow_n11["n11_input"] = "j2_normalized"
