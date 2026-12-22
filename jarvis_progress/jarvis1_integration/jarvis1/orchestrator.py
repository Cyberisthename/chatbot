"""JARVIS-1 orchestrator: one conversational turn through the connected NEURON modules.

Live decision path : front end -> N8 callosum (wrapping N7 HSR) for structured asks
                     -> N7 HSR full-corpus fallback -> N4 E-auto memory + BM25 evidence audit
                     -> WordNet dictionary -> honest "I don't know".
Shadow             : N11 A4 runs on every turn; its output is logged/compared, never used.
"""
from __future__ import annotations
import json, logging, random, re, time, traceback
from pathlib import Path

from .state import ConversationState, Turn, ModuleCall, KNOWN, UNKNOWN, FALSE, CONFLICT, UNCERTAIN, NA
from . import frontend as FE
from .modules import N4Memory, BM25Evidence, Dictionary, N7Reasoner, N8Comm, N11Shadow, timed

HERE = Path(__file__).resolve().parent.parent
LOGDIR = HERE / "logs"
log = logging.getLogger("jarvis1")

JOKES = [
    "Why did the neuron break up with the synapse? It needed some space.",
    "I told my memory module a joke about retrieval. It's still searching for the punchline.",
    "Why don't scientists trust atoms? Because they make up everything.",
    "What do you call a fake noodle? An impasta.",
    "Why was the math book sad? It had too many problems.",
    "I'd tell you a UDP joke, but you might not get it.",
]
GENERIC = {"wrote", "write", "written", "author", "who", "book", "books", "novel", "the", "what", "which", "whom", "is", "was", "tell",
           "me", "know", "do", "you", "please", "jarvis", "hey", "of", "by", "a", "an", "did", "does", "in", "my", "notes", "on", "about",
           "s", "i", "am", "like", "really", "actually", "exactly", "again", "remind", "number"}


def ctoks(s):
    out = set()
    for t in FE.toks(s.replace("’", "'")):
        t = t.strip("'").removesuffix("'s")
        if not t or t in GENERIC or t in FE.FUNCTION:
            continue
        out.add(t)
    return out


def htoks(s):
    """content tokens with hyphenated words split (neuron-4 -> neuron, 4)."""
    out = set()
    for t in ctoks(s):
        out.add(t)
        if "-" in t:
            out |= {p for p in t.split("-") if len(p) >= 2 and p not in GENERIC}
    return out


def stem(t):
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > 4 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def expected_type(q):
    ql = q.lower()
    if re.search(r"^(when|what year|which year)\b|\bwhat year\b|\bwhen (was|did|is)\b", ql):
        return "time"
    if re.search(r"^how (many|much)\b|\bhow many\b", ql):
        return "number"
    if re.search(r"^(who|whom)\b|\bwho (is|was|wrote|invented|founded|discovered)\b", ql):
        return "person"
    return None


def type_ok(ans, typ):
    a = str(ans)
    if typ == "time":
        return bool(re.search(r"\b\d{3,4}\b|\b(january|february|march|april|may|june|july|august|september|october|november|december|octember|century|bc|ad)\b", a, re.I))
    if typ == "number":
        return bool(re.search(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|zero|none|dozen|hundred)\b", a, re.I))
    if typ == "person":
        return bool(re.search(r"[A-Z][a-z]", a)) and not re.fullmatch(r"[\d.\s]+", a)
    return True


def norm(s):
    return re.sub(r"\s+", " ", str(s).casefold()).strip(" .,;:!?\"'")


class Jarvis:
    def __init__(self, shadow_n11=True, log_dir=LOGDIR, verbose=False):
        t0 = time.perf_counter()
        self.diag = {"load_ms": {}, "load_errors": {}}

        def load(name, fn):
            t = time.perf_counter()
            try:
                return fn()
            except Exception as e:
                self.diag["load_errors"][name] = f"{type(e).__name__}: {e}"
                log.exception("load %s failed", name)
                return None
            finally:
                self.diag["load_ms"][name] = round((time.perf_counter() - t) * 1000, 1)

        self.n7 = load("N7", N7Reasoner)
        self.n8 = load("N8", lambda: N8Comm(self.n7.facts)) if self.n7 else None
        self.n4 = load("N4", N4Memory)
        self.bm25 = load("BM25", BM25Evidence)
        self.dict = load("WordNet", Dictionary)
        self.n11 = load("N11", lambda: N11Shadow(self.n7)) if (shadow_n11 and self.n7) else None
        facts = self.n7.facts if self.n7 else []
        self.F = {f["id"]: f for f in facts}
        self.author_slots = [f for f in facts if f["slot"].startswith("author of ")]
        self.direct_facts = [f for f in facts if f["kind"] not in ("definition", "work") and not f["slot"].startswith(("work by", "means ", "definition of"))]
        from collections import Counter
        self.slot_df = Counter(t for f in self.direct_facts for t in {stem(x) for x in htoks(f["slot"]) if "-" not in x})
        cards = self.n7.ad.cards if self.n7 else []
        self.lex = FE.Lexicon(cards, [f["slot"] for f in facts])
        self.state = ConversationState()
        self.log_dir = Path(log_dir)
        (self.log_dir / "sessions").mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.diag["total_load_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        self._rng = random.Random(7)

    # ------------------------------------------------------------------ public
    def new_session(self):
        self.state = ConversationState()
        return self.state.session_id

    def chat(self, raw: str) -> Turn:
        t0 = time.perf_counter()
        turn = Turn(turn_id=len(self.state.turns) + 1, user_raw=raw)
        try:
            self._turn(turn)
        except Exception as e:  # last-resort guard: chat never crashes
            turn.fallbacks.append(f"orchestrator exception: {type(e).__name__}: {e}")
            turn.calls.append(ModuleCall("orchestrator", "Jarvis._turn", raw, None, 0, False, traceback.format_exc(limit=4)))
            turn.response = turn.response or "Sorry — something went wrong on my side handling that. Could you rephrase?"
            turn.status = UNKNOWN
            turn.intent = turn.intent or "error"
        # N11 shadow (after the live answer is fixed; cannot influence it)
        if self.n11 is not None:
            self._shadow(turn)
        turn.latency_ms = (time.perf_counter() - t0) * 1000
        self.state.turns.append(turn)
        self._log(turn)
        return turn

    # ------------------------------------------------------------------ turn
    def _turn(self, turn: Turn):
        st = self.state
        text, corr, unknown = FE.normalize(turn.user_raw, self.lex)
        turn.normalized, turn.corrections = text, corr
        if not re.search(r"[A-Za-z0-9]", text):
            return self._say(turn, "nonsense", "Hmm, I didn't catch any words there. What would you like to know?", NA)
        words = [w for w in FE.toks(text) if w.isalpha()]
        if words and len(unknown) / len(words) >= 0.6 and len(words) <= 6 and not re.search(r"\?$", text) or (words and len(unknown) == len(words)):
            return self._say(turn, "nonsense", f"I couldn't make sense of \"{turn.user_raw.strip()}\" — is that a typo, or a word I should know? Try rephrasing and I'll take another shot.", NA)

        tl = text.lower()
        # conversation-level meta
        if re.fullmatch(r"(why|why\?|how do you know( that)?|are you sure|(what'?s|what is) (your|the) source|source|says who|how come)[?!. ]*", tl) and st.turns:
            return self._explain_last(turn)
        if re.search(r"\b(repeat that|say that again|what did you (just )?say)\b", tl) and st.turns:
            return self._say(turn, "repeat", "I said: " + st.turns[-1].response, NA)
        m = re.search(r"\b(?:my name is|call me|i am called)\s+([A-Za-z][\w\-]*)", text, re.I)
        if m:
            st.user_facts["name"] = m.group(1).capitalize()
            return self._say(turn, "user_memory", f"Nice to meet you, {st.user_facts['name']}! I'll remember that for this conversation.", KNOWN, prov=[{"module": "session", "source": "user said"}])
        m = re.search(r"\bremember (?:that )?(.+)", text, re.I)
        if m and not re.search(r"\bdo you remember\b", tl):
            st.user_facts.setdefault("notes", []).append(m.group(1).rstrip(".!"))
            return self._say(turn, "user_memory", f"Got it — I'll keep in mind that {m.group(1).rstrip('.!')}.", KNOWN, prov=[{"module": "session", "source": "user said"}])
        if re.search(r"\bwhat(?: is|'s)? my name\b|\bwho am i\b|\bdo you (know|remember) my name\b", tl):
            n = st.user_facts.get("name")
            return self._say(turn, "user_memory", f"You told me your name is {n}." if n else "You haven't told me your name yet — what should I call you?", KNOWN if n else UNKNOWN, prov=[{"module": "session", "source": "user said"}] if n else [])
        if re.search(r"\bwhat did (i|we) (tell|say|talk about|ask)|\bwhat have we talked about\b|\bwhat was my (first|last) question\b", tl):
            return self._recap(turn)

        if re.fullmatch(r"((lol|lmao|haha+|ok|okay|k|cool|nice|sure|alright|right|got it|hmm+|huh|oh|ah|yep|yeah|nope|wow)[\s!.,?]*){1,3}", tl):
            return self._say(turn, "smalltalk:ack", "👍 Anything else you want to know?", NA, decided="jarvis1.smalltalk")
        sm = FE.classify_smalltalk(text)
        if sm:
            return self._smalltalk(turn, sm)
        calc = FE.arithmetic(text)
        if calc:
            expr, v = calc
            return self._say(turn, "arithmetic", f"{expr.replace('**', '^').strip()} = {v}", KNOWN, prov=[{"module": "jarvis1.calc", "source": "local arithmetic (not a NEURON module)"}])

        resolved, notes, need = FE.resolve_references(text, st.focus)
        if not need:
            st.focus["last_question"] = resolved
        turn.resolved, turn.resolution_notes = resolved, notes
        if need:
            what = "who you mean" if need == "person" else "what \"it\" refers to"
            return self._say(turn, "clarify_reference", f"Quick check — I'm not sure {what}. We haven't talked about anyone or anything like that yet. Who or what do you have in mind?", UNKNOWN, act="clarify")
        self._knowledge(turn, resolved)

    # ------------------------------------------------------------------ knowledge path
    def _knowledge(self, turn, q):
        ql = q.lower()
        # 1) structured asks for N8/N7
        sq = self._structured(q)
        if sq and sq.get("_clarify"):
            opts = sq["_clarify"]
            return self._say(turn, "clarify_ambiguous", f"That could mean a few things in my notes — did you mean {', '.join(opts[:-1])} or {opts[-1]}?", UNKNOWN, act="clarify")
        vague = sq.pop("_vague", None) if sq else None
        if vague:
            sq = None
        if sq and sq.get("_author_works"):
            return self._author_works(turn, sq)
        if sq:
            turn.intent = "fact:" + sq["task"]
            turn.query = sq
            return self._reason(turn, sq)
        # 2) definitions
        m = re.search(r"\bwhat does (?:the word )?['\"]?([a-z][a-z \-]{1,30}?)['\"]? mean\b|\bdefine ([a-z][a-z \-]{1,30})|\bmeaning of (?:the word )?([a-z][a-z \-]{1,30})|^what(?: is| are)? (?:an? )?([a-z][a-z\-]{2,25}(?: [a-z\-]{3,20})?)\??$", ql)
        if m:
            word = next(g for g in m.groups() if g).strip(" ?.")
            if self._define(turn, word, strict=bool(m.group(4) is None)):
                return
        if vague:
            return self._say(turn, "clarify_vague", f"Which one do you mean — {', '.join(vague[:-1])} or {vague[-1]}?", UNKNOWN, act="clarify")
        # 3) open memory questions: N4 E-auto + BM25 evidence audit
        return self._open(turn, q)

    def _find_work(self, mention):
        mt = {stem(t) for t in ctoks(mention)}
        if not mt:
            return []
        scored = []
        for f in self.author_slots:
            w = f["slot"].removeprefix("author of ")
            wt = {stem(t) for t in ctoks(w)}
            if not wt:
                continue
            ov = len(mt & wt)
            if ov == 0:
                continue
            cov_m, cov_w = ov / len(mt), ov / len(wt)
            if cov_m >= 0.6:
                scored.append((cov_m + 0.5 * cov_w, w, f))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return []
        best = scored[0][0]
        return [s for s in scored if s[0] >= best - 1e-9]

    def _cov_w(self, mention, work):
        mt = {stem(t) for t in ctoks(mention)}; wt = {stem(t) for t in ctoks(work)}
        return len(mt & wt) / max(1, len(wt))

    def _find_work_all(self, mention):
        mt = {stem(t) for t in ctoks(mention)}
        out = []
        for f in self.author_slots:
            w = f["slot"].removeprefix("author of ")
            wt = {stem(t) for t in ctoks(w)}
            if mt and mt <= wt:
                out.append((1.0, w, f))
        return out

    def _author_of(self, work):
        return [f for f in self.author_slots if f["slot"] == "author of " + work and not f["weak"]]

    def _structured(self, q):
        ql = q.lower().strip()
        # same author of both
        m = re.search(r"(?:same (?:person|author|writer|guy|one)\b.*?\b(?:write|wrote|behind|for)\b|write|wrote|author of) both (.+?) and (.+?)[?.!]*$", ql) or \
            re.search(r"(?:were|was|are|is) (.+?) and (.+?) (?:written|both written) by the same (?:person|author|writer)", ql) or \
            re.search(r"same (?:person|author|writer|guy) (?:write|wrote) (.+?) and (.+?)[?.!]*$", ql)
        if m:
            wa, wb = self._find_work(m.group(1)), self._find_work(m.group(2))
            if wa and wb:
                return {"text": q, "task": "same_author_both", "work_a": FE_norm(wa[0][1]), "work_b": FE_norm(wb[0][1]), "_works": (wa[0][1], wb[0][1])}
            return {"text": q, "task": "same_author_both", "work_a": norm(m.group(1)), "work_b": norm(m.group(2)), "_works": (m.group(1), m.group(2))}
        # what else did the author of X write
        m = re.search(r"(?:author|writer) of (.+?) (?:also )?(?:write|wrote)|besides (.+?),? what (?:else|other)|other than (.+?),? what (?:else|other)", ql)
        if m:
            mention = next(g for g in m.groups() if g)
            ws = self._find_work(mention)
            if ws:
                return {"text": q, "task": "other_work", "work": FE_norm(ws[0][1]), "_work": ws[0][1]}
        # works by a person
        m = re.search(r"what (?:else |other (?:books|works|stuff) )?(?:did|has) (.+?) (?:also )?(?:write|written)\b|(?:books|works|novels|stuff) (?:written )?by (.+?)[?.!]*$|what (?:books|works|novels) did (.+?) write", ql)
        if m:
            person = next(g for g in m.groups() if g).strip()
            if not self._find_work(person) or re.search(r"\belse\b", ql):
                return {"text": q, "_author_works": person, "_else": bool(re.search(r"\b(else|other)\b", ql))}
        # who wrote X
        m = re.search(r"who (?:wrote|write|is the author of|authored|was the author of) (.+?)[?.!]*$|(?:author|writer) of (.+?)[?.!]*$|(.+?) (?:was|is) (?:written|authored) by (?:who|whom)", ql)
        if m:
            mention = next(g for g in m.groups() if g)
            ws = self._find_work(mention)
            if ws:
                authors = {norm(f["value"]).split()[-1] for _, _, f in ws}
                if len(authors) > 1 and len(ws) > 1:
                    return {"_clarify": sorted({w for _, w, _ in ws})[:4]}
                # vague mention (covers little of the title) that fits several authors' works -> clarify
                allw = self._find_work_all(mention)
                if len({norm(f["value"]).split()[-1] for _, _, f in allw}) > 1 and self._cov_w(mention, ws[0][1]) < 0.5:
                    return {"_clarify": sorted({w.title() for _, w, _ in allw})[:4]}
                return {"text": q, "task": "direct", "slot": "author of " + ws[0][1], "_work": ws[0][1]}
            return {"text": q, "task": "direct", "slot": "author of " + norm(mention), "_work": mention, "_missing_entity": True}
        # comparisons
        cmpm = re.search(r"\b(higher|better|bigger|larger|greater|more|lower|worse|smaller|less)\b", ql)
        dif = re.search(r"\bdifference between (.+?) and (.+?)[?.!]*$|\bhow much (?:higher|better|bigger|more) (?:is|was) (.+?) than (.+?)[?.!]*$", ql)
        sides = None
        if dif:
            g = [x for x in dif.groups() if x]
            sides = g[:2]
            task = "difference"
        elif cmpm:
            m = re.search(r"(?:is|was|did) (.+?) (?:higher|better|bigger|larger|greater|more|lower|worse|smaller|less)\w* than (.+?)[?.!]*$", ql)
            if m:
                sides = [m.group(1), m.group(2)]
                task = "yes_no_greater" if cmpm.group(1) in ("higher", "better", "bigger", "larger", "greater", "more") else "yes_no_less"
            else:
                m = re.search(r"[,:]?\s*(?:the )?([\w\-\. ]+?) or (?:the )?([\w\-\. ]+?)[?.!]*$", ql)
                if m:
                    sides = [m.group(1).split(",")[-1], m.group(2)]
                    task = "compare_higher" if cmpm.group(1) in ("higher", "better", "bigger", "larger", "greater", "more") else "compare_lower"
        if sides:
            shared = ctoks(ql) - ctoks(sides[0]) - ctoks(sides[1]) - {"higher", "better", "bigger", "larger", "greater", "more", "lower", "worse", "smaller", "less", "which", "difference", "between", "much", "one"}
            allq = ctoks(ql)
            sa = self._side_slot(ctoks(sides[0]) - ctoks(sides[1]), allq)
            sb = self._side_slot(ctoks(sides[1]) - ctoks(sides[0]), allq)
            if sa and sb and sa != sb:
                lab = lambda s: " ".join(w for w in FE.toks(s) if w not in ("the", "a")).strip()
                if task == "yes_no_less":
                    return {"text": q, "task": "yes_no_greater", "slot_a": sb, "slot_b": sa, "label_a": lab(sides[1]), "label_b": lab(sides[0])}
                return {"text": q, "task": task, "slot_a": sa, "slot_b": sb, "label_a": lab(sides[0]), "label_b": lab(sides[1])}
        # generic single-slot fact
        best = self._best_slot(ctoks(ql), typ=expected_type(ql))
        if best:
            return {"text": q, "task": "direct", "slot": best}
        # vague head noun that matches exactly one stored subject -> ask instead of guessing
        heads = {stem(t) for t in ctoks(ql)} - {"happen", "start", "begin", "end", "when", "where", "year", "date", "time"}
        if len(heads) == 1:
            h = next(iter(heads))
            cands = sorted({f["slot"] for f in self.direct_facts if h in {stem(x) for x in ctoks(f["slot"])} and len(ctoks(f["slot"])) >= 2})
            if 1 <= len(cands) <= 3 and self.slot_df.get(h, 99) <= 3:
                subj = [re.sub(r" (was fought in|launched in|began in|was|is|in)$", "", c) for c in cands]
                return {"_vague": [s.title() for s in subj] if len(subj) > 1 else [f"the {subj[0].title()} (that's the only one I know)", "something else"]}
        return None

    def _score_slot(self, qt, slot):
        st = {stem(t) for t in htoks(slot) if "-" not in t}
        qt = {p for t in qt for p in ([t] + (t.split("-") if "-" in t else [])) if "-" not in p}
        qs = {stem(t) for t in qt}
        if not st:
            return 0, 0
        ov = st & qs
        rare = [t for t in ov if self.slot_df[t] <= 8 and not t.isdigit()]
        if not rare:
            return 0, 0
        return len(ov) / len(st), len(ov)

    def _best_slot(self, qt, numeric_only=False, typ=None):
        best, bscore = None, (0, 0)
        for f in self.direct_facts:
            if typ and not type_ok(f["value"], typ):
                continue
            if numeric_only:
                try:
                    float(str(f["value"]).lstrip("~≈"))
                except ValueError:
                    continue
            sc = self._score_slot(qt, f["slot"])
            if sc > bscore:
                best, bscore = f["slot"], sc
        if best and bscore[0] >= 0.6 and bscore[1] >= 2 or (best and bscore[0] >= 0.99):
            return best
        return None

    def _side_slot(self, dist, allq):
        """Numeric slot that contains the side's distinguishing tokens; rank by overlap with the whole question."""
        dist = {stem(t) for t in dist}
        if not dist:
            return None
        qs = {stem(t) for t in allq}
        best, bs = None, (0, 0)
        for f in self.direct_facts:
            try:
                float(str(f["value"]).lstrip("~≈"))
            except ValueError:
                continue
            st = {stem(t) for t in ctoks(f["slot"])}
            if not dist <= st:
                continue
            sc = (len(st & qs) / len(st), len(st & qs))
            if sc > bs:
                best, bs = f["slot"], sc
        return best

    def _best_numeric_slot(self, qt):
        return self._best_slot(qt, numeric_only=True)

    def _reason(self, turn, sq):
        """N8 callosum (wrapping N7 HSR) first; N7 full-corpus as fallback; N4 as cross-check."""
        q = {k: v for k, v in sq.items() if not k.startswith("_")}
        r8 = r7 = None
        if self.n8 and self.n7:
            cards, _ = self.n7.retrieve_cards(q["text"], k=2)
            out, call = self.n8.answer(q, cards)
            turn.calls.append(call)
            if out:
                r8 = out["result"]
        else:
            turn.fallbacks.append("N8 unavailable")
        if self.n7 and (r8 is None or (r8.get("answer") is None and "veto" not in str(r8.get("decision")) and "challenge" not in str(r8.get("decision")))):
            r7, call = self.n7.answer(q)
            turn.calls.append(call)
            if r8 is not None:
                turn.fallbacks.append("N8 abstained without veto -> asked N7 HSR over full corpus")
        n4, call = (None, None)
        if self.n4:
            n4, call = self.n4.ask(turn.resolved or turn.normalized)
            turn.calls.append(call)
        res, by = None, ""
        if r8 is not None and r8.get("answer") is not None:
            res, by = r8, "N8.callosum(N7.hsr)"
        elif r7 is not None and r7.get("answer") is not None:
            res, by = r7, "N7.hsr"
        vetoed = r8 is not None and r8.get("answer") is None and ("veto" in str(r8.get("decision")) or "challenge" in str(r8.get("decision")))
        if vetoed and res is not None:
            # N8 boundary veto (conflict/weak) overrides a later N7 answer
            res, by = None, ""
        task = q["task"]
        if res is not None:
            ans = str(res["answer"])
            deps = [self.F[d] for d in res.get("deps") or [] if d in self.F]
            turn.provenance = [{"module": by, "fact_id": f["id"], "card": f["card"], "slot": f["slot"], "value": f["value"]} for f in deps]
            n4a = (n4 or {}).get("answer")
            if n4a is not None and task == "direct":
                agree = norm(n4a) in norm(ans) or norm(ans) in norm(n4a)
                turn.provenance.append({"module": "N4.memory", "cross_check": "agree" if agree else "disagree", "n4_answer": n4a})
            return self._say(turn, turn.intent, self._render(sq, ans, deps), KNOWN, decided=by, answer=ans, focus=self._focus_from(sq, ans))
        # abstentions: keep unknown vs false vs conflict vs uncertain apart
        src = r8 if r8 is not None else (r7 or {})
        dec = str((r8 or {}).get("decision")) + " " + str((r7 or {}).get("decision"))
        n8msgs = []
        for c in turn.calls:
            if c.module == "N8.callosum" and c.ok:
                n8msgs = c.response.get("messages", [])
        reasons = " ".join(str(m.get("payload")) for m in n8msgs)
        if task == "same_author_both" and ("different authors" in dec or "contradiction" in dec or "veto" in dec):
            wa, wb = sq["_works"]
            aa = self._author_of(FE_norm(wa)) or []
            ab = self._author_of(FE_norm(wb)) or []
            if aa and ab and norm(aa[0]["value"]) != norm(ab[0]["value"]):
                turn.provenance = [{"module": "N7.hsr", "card": f["card"], "slot": f["slot"], "value": f["value"]} for f in aa[:1] + ab[:1]]
                return self._say(turn, turn.intent, f"No — different authors. {aa[0]['slot'][10:].title()} is by {aa[0]['value']}, while {ab[0]['slot'][10:].title()} is by {ab[0]['value']}.", FALSE, decided="N7.hsr(compose:different authors)", answer="no", focus={"work": wb, "person": ab[0]["value"], "template": "who wrote {X}?"})
        if "conflict:" in reasons or "conflict" in dec:
            vals = sorted({f"{f['value']} ({f['card']})" for f in self.n7.facts if f["slot"] in ([q.get("slot")] + [q.get("slot_a"), q.get("slot_b")])})
            return self._say(turn, turn.intent, f"My notes disagree on that, so I won't pick one: {'; '.join(vals)}.", CONFLICT, decided="N8.boundary veto (conflict)")
        if "weak:" in reasons or "weak" in dec or "uncertain" in dec:
            vals = sorted({f"~{f['value']} (marked approximate/unverified in {f['card']})" for f in self.n7.facts if f["slot"] == q.get("slot")})
            return self._say(turn, turn.intent, f"I only have an unverified estimate for that ({'; '.join(vals) or 'hedged source'}), so I can't confirm it.", UNCERTAIN, decided="N8.boundary veto (weak)")
        # unknown: maybe N4 / BM25 know it under different wording
        return self._open(turn, turn.resolved or turn.normalized, structured_failed=True)

    def _author_works(self, turn, sq):
        person = sq["_author_works"]
        turn.intent = "fact:works_by"
        if not self.n8:
            turn.fallbacks.append("N8 unavailable")
            return self._open(turn, turn.resolved)
        # map loose person mention to an author in memory
        pt = ctoks(person)
        authors = {}
        for f in self.author_slots:
            at = ctoks(f["value"])
            if pt and pt <= at or (pt & at and len(pt & at) >= max(1, len(pt) - 0)):
                authors[f["value"]] = f
        if not authors:
            return self._say(turn, turn.intent, f"I don't have any works by {person} in my notes, so I can't say.", UNKNOWN, decided="N8 (no matching author)")
        author = sorted(authors, key=len)[0]
        exclude = None
        if sq.get("_else") and self.state.focus.get("work"):
            exclude = "author of " + FE_norm(self.state.focus["work"])
        out, call = self.n8.request_author_works(author, exclude)
        turn.calls.append(call)
        turn.query = {"n8_request": {"author": author, "exclude_slot": exclude}}
        works = []
        if out:
            seen = set()
            for f in out["facts"]:
                w = f["slot"][10:]
                if norm(w) not in seen:
                    seen.add(norm(w)); works.append((w, f))
        if not works:
            if exclude:
                return self._say(turn, turn.intent, f"{self.state.focus.get('work')} is the only {author} work in my notes — I don't have anything else by them.", UNKNOWN, decided="N8.request(author)")
            return self._say(turn, turn.intent, f"I don't have any works by {author} in my notes.", UNKNOWN, decided="N8.request(author)")
        turn.provenance = [{"module": "N8.request(author)", "card": f["card"], "slot": f["slot"], "value": f["value"]} for _, f in works]
        names = [w.title() if w.islower() else w for w, _ in works]
        txt = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        lead = "Besides that, " if exclude else ""
        return self._say(turn, turn.intent, f"{lead}{author} wrote {txt} (that's what my notes have).", KNOWN, decided="N8.request(author)", answer=txt, focus={"person": author, "work": names[0], "template": "who wrote {X}?"})

    def _define(self, turn, word, strict=True):
        if not self.dict:
            return False
        senses, call = self.dict.define(word)
        turn.calls.append(call)
        if not senses:
            if strict:
                turn.intent = "definition"
                self._say(turn, "definition", f"I couldn't find \"{word}\" in my dictionary. Is it spelled right?", UNKNOWN, decided="WordNet miss")
                return True
            return False
        turn.intent = "definition"
        s0 = senses[0]
        d0 = s0.get("definition") or s0.get("gloss") or str(s0)
        pos0 = s0.get("pos", "")
        msg = f"\"{word}\" ({pos0}) means: {d0}."
        other = [s for s in senses[1:] if (s.get("definition") or "") != d0]
        if other:
            o = other[0]
            msg += f" It can also mean: {o.get('definition')} ({o.get('pos', '')}). If you meant a specific sense, tell me."
        turn.provenance = [{"module": "WordNet", "source": "Princeton WordNet 3.0 via chat_rag/dictionary_lookup.py"}]
        self._say(turn, "definition", msg, KNOWN, decided="WordNet", answer=d0, focus={"thing": word, "template": "what does {X} mean?"})
        return True

    def _open(self, turn, q, structured_failed=False):
        turn.intent = turn.intent or "open_question"
        n4 = None
        if self.n4 and not any(c.module == "N4.memory" for c in turn.calls):
            n4, call = self.n4.ask(q)
            turn.calls.append(call)
        elif self.n4:
            n4 = next(c.response for c in turn.calls if c.module == "N4.memory")
        rb = None
        hits = []
        if self.bm25:
            hits, c1 = self.bm25.search_curated(q)
            turn.calls.append(c1)
            rb, c2 = self.bm25.reason(q, hits)
            turn.calls.append(c2)
            if not (rb and rb.get("decision") in ("answer", "dictionary", "conflict", "uncertain")):
                hits, c1 = self.bm25.search(q)
                turn.calls.append(c1)
                rb, c2 = self.bm25.reason(q, hits)
                turn.calls.append(c2)
        n4_ok = False
        if n4 and n4.get("answer") is not None and n4.get("confidence", 0) >= 0.6:
            ent = ctoks((n4.get("mapped") or {}).get("entity") or "")
            att = ctoks((n4.get("mapped") or {}).get("attr") or "")
            qt = {stem(t) for t in ctoks(q)}
            att = att - {"value", "verdict", "result", "outcome"}
            ent = {t for t in ent if not t.isdigit()}
            wh = (re.match(r"\s*(where|when|who|what|how)", q.lower()) or [None, None])[1]
            q5 = {t[:5] for t in qt}
            att_ok = (not att) or bool({t[:5] for t in att} & q5) or (wh == "where" and bool(att & {"habitat", "location", "port", "home", "city", "place"})) \
                or (wh == "when" and bool(att & {"year", "date", "month", "time"}))
            n4_ok = (bool(ent) and {stem(t) for t in ent} <= qt and att_ok and float((n4.get("mapped") or {}).get("map_score") or 0) >= 8
                     and type_ok(n4.get("answer"), expected_type(q)))
            if not n4_ok:
                turn.fallbacks.append(f"N4 answer {n4.get('answer')!r} rejected: mapped entity/attr {sorted(ent)}/{sorted(att)} not all in question")
        rb_ok = rb is not None and rb.get("decision") in ("answer", "dictionary") and rb.get("answer")
        if rb_ok and rb.get("decision") == "answer":
            sup = {stem(t) for t in htoks(rb.get("support") or "")}
            qt2 = {stem(t) for t in ctoks(q)} - {"happen", "go", "use", "start", "live", "like", "mean", "much", "many", "far", "long", "big", "color", "colour"}
            missing = qt2 - sup
            why = None
            if qt2 and len(missing) / len(qt2) > 0.25:
                why = f"support sentence lacks question terms {sorted(missing)}"
            elif not type_ok(rb.get("answer"), expected_type(q)):
                why = f"answer {rb.get('answer')!r} is not the expected type ({expected_type(q)})"
            if why:
                turn.fallbacks.append("BM25.reason_sort answer rejected: " + why)
                rb_ok = False
        if n4_ok:
            ans = str(n4["answer"])
            turn.provenance = [{"module": "N4.memory", "mapped": n4.get("mapped"), "confidence": n4.get("confidence")}]
            if rb_ok:
                agree = norm(ans) in norm(rb["answer"]) or norm(rb["answer"]) in norm(ans)
                turn.provenance.append({"module": "BM25.reason_sort", "cross_check": "agree" if agree else "disagree", "answer": rb["answer"], "support": rb.get("support")})
                if not agree:
                    return self._say(turn, turn.intent, f"I'm getting two different answers from my notes ({ans} vs {rb['answer']}), so I'd rather not guess.", CONFLICT, decided="N4 vs BM25 disagreement")
            m = (n4.get("mapped") or {})
            return self._say(turn, turn.intent, f"{ans} — that's the {m.get('attr')} I have stored for {m.get('entity')}.", KNOWN, decided="N4.memory", answer=ans, focus={"thing": m.get("entity")})
        if rb_ok and rb["decision"] == "answer":
            top_src = next((h.get("source") for h in (hits or []) if h.get("text") and (rb.get("support") or "")[:40] in h.get("text")), None)
            if top_src in ("literature", "history", "cyber_ai"):
                turn.fallbacks.append(f"BM25 support came from book pack {top_src!r}; not treated as an answer")
                turn.provenance = [{"module": "BM25.reason_sort", "support": rb.get("support"), "source": top_src, "used": False}]
                return self._say(turn, turn.intent, f"I don't know that one. The closest thing I found was a line from a book in my library (\"{(rb.get('support') or '')[:120]}\"), which doesn't actually answer it — so I won't guess.", UNKNOWN, decided="BM25 book-pack hit rejected")
        if rb_ok:
            ans = rb["answer"]
            sup = rb.get("support") or ""
            turn.provenance = [{"module": "BM25.reason_sort", "support": sup, "trace": (rb.get("trace") or [])[:2]}]
            if rb["decision"] == "dictionary":
                body = ans.split("\n")
                return self._say(turn, "definition", "From the dictionary: " + (body[1] if len(body) > 1 else ans), KNOWN, decided="BM25.reason_sort(dictionary)", answer=ans)
            sup_clean = re.sub(r"^(.+?[.!?])\s+\1$", r"\1", sup.strip())
            return self._say(turn, turn.intent, f"{ans}. (From my notes: \"{sup_clean[:220]}\")" if sup_clean and norm(sup_clean) != norm(ans) else f"{ans}.", KNOWN, decided="BM25.reason_sort", answer=ans)
        if rb is not None and rb.get("decision") == "conflict":
            return self._say(turn, turn.intent, "My sources disagree on that, so I won't pick one.", CONFLICT, decided="BM25.reason_sort(conflict)")
        if rb is not None and rb.get("decision") == "uncertain":
            return self._say(turn, turn.intent, "I only have an unverified/approximate figure for that, so I can't confirm it.", UNCERTAIN, decided="BM25.reason_sort(uncertain)")
        # Final fallback: unknown. Say so plainly.
        topic = re.sub(r"[?.!]+$", "", q).strip()
        return self._say(turn, turn.intent, f"I don't know that one — there's nothing about it in my local knowledge, and I'd rather not make something up. (I only answer from my stored notes, the book packs and the dictionary.)", UNKNOWN, decided="no module had support")

    # ------------------------------------------------------------------ rendering
    def _render(self, sq, ans, deps):
        task = sq["task"]
        if task == "direct":
            slot = sq["slot"]
            if slot.startswith("author of "):
                w = sq.get("_work") or slot[10:]
                w = w if any(c.isupper() for c in w) else w.title()
                return f"{w} was written by {ans}."
            if slot.startswith("capital of "):
                return f"The capital of {slot[11:].title()} is {ans}."
            sup = deps[0]["raw"] if deps else ""
            card = next((c for c in self.n7.ad.cards if deps and c["id"] == deps[0]["card"]), None)
            sent = ""
            if card:
                sents = re.split(r"(?<=[.!?])\s+", card["text"])
                sent = next((s for s in sents if str(ans) in s), sents[0])
            return f"{ans}. (From my notes: \"{sent}\")" if sent else f"{ans}."
        if task in ("compare_higher", "compare_lower"):
            vals = "; ".join(f"{d['slot']} = {d['value']}" for d in deps)
            return f"{ans} — " + ("it's the higher one" if task == "compare_higher" else "it's the lower one") + (f" ({vals})." if vals else ".")
        if task == "difference":
            vals = " vs ".join(f"{d['value']}" for d in deps)
            return f"The difference is {ans}" + (f" ({vals})." if vals else ".")
        if task == "yes_no_greater":
            vals = "; ".join(f"{d['slot']} = {d['value']}" for d in deps)
            return f"{ans.capitalize()}." + (f" ({vals})" if vals else "")
        if task == "same_author_both":
            wa, wb = sq["_works"]
            return f"Yes — {ans} wrote both {wa.title()} and {wb.title()}."
        if task == "other_work":
            w = sq.get("_work")
            return f"The author of {w.title()} also wrote {ans}."
        return str(ans)

    def _focus_from(self, sq, ans):
        task = sq["task"]
        if task == "direct" and sq["slot"].startswith("author of "):
            return {"work": (sq.get("_work") or sq["slot"][10:]).title(), "person": ans, "template": "who wrote {X}?"}
        if task == "direct" and sq["slot"].startswith("capital of "):
            return {"place": sq["slot"][11:].title(), "thing": sq["slot"][11:].title(), "template": "what is the capital of {X}?"}
        if task == "same_author_both":
            return {"person": ans, "work": sq["_works"][1]}
        if task == "other_work":
            return {"work": ans}
        return {}

    # ------------------------------------------------------------------ misc acts
    def _smalltalk(self, turn, kind):
        name = self.state.user_facts.get("name")
        hi = f", {name}" if name else ""
        R = {
            "greeting": f"Hey{hi}! What's on your mind?",
            "how_are_you": "Running fine — all my modules loaded. What can I help with?",
            "thanks": "Anytime!",
            "bye": f"See you{hi}!",
            "identity": "I'm JARVIS — a local assistant. I answer from my stored notes, book packs and a dictionary, reason over them, and tell you when I don't know.",
            "sentience": "No — I'm a program matching your words against stored knowledge and rules. No feelings, no consciousness, just retrieval and reasoning.",
            "laugh": "Glad that landed. 😄",
            "bored": "Want a joke, or ask me something weird — like who wrote Dracula or what the capital of Zorblax is.",
        }
        if kind == "joke":
            j = JOKES[self._rng.randrange(len(JOKES))]
            return self._say(turn, "joke", j, NA, decided="jarvis1.smalltalk(local joke list)")
        return self._say(turn, "smalltalk:" + kind, R[kind], NA, decided="jarvis1.smalltalk")

    def _recap(self, turn):
        prev = [t for t in self.state.turns if t.intent not in ("smalltalk:greeting",)]
        if not prev:
            return self._say(turn, "recap", "We haven't talked about anything yet.", NA)
        if re.search(r"\bfirst\b", turn.normalized.lower()):
            first = next((t for t in self.state.turns if t.intent.startswith(("fact", "open", "definition"))), prev[0])
            return self._say(turn, "recap", f"Your first question was \"{first.user_raw}\" — I answered: {first.response}", NA, decided="session history")
        items = "; ".join(f"\"{t.user_raw}\"" for t in prev[-4:])
        extra = f" You also told me: {'; '.join(self.state.user_facts.get('notes', []))}." if self.state.user_facts.get("notes") else ""
        return self._say(turn, "recap", f"So far you asked: {items}.{extra}", NA, decided="session history")

    def _explain_last(self, turn):
        last = next((t for t in reversed(self.state.turns) if t.provenance or t.decided_by), None)
        if not last:
            return self._say(turn, "explain", "I didn't claim anything that needs a source yet.", NA)
        if last.status in (UNKNOWN,):
            return self._say(turn, "explain", "I said I didn't know because none of my modules (memory, evidence search, reasoner) found support for it.", NA)
        if last.status in (CONFLICT, UNCERTAIN):
            return self._say(turn, "explain", f"For \"{last.user_raw}\" I held back because {last.decided_by}: my stored sources disagree or are marked unverified, and repeating a source doesn't settle it.", NA)
        bits = []
        for p in last.provenance[:3]:
            if p.get("card"):
                bits.append(f"{p.get('module')}: '{p.get('slot')}' = {p.get('value')} from {p['card']}")
            elif p.get("support"):
                bits.append(f"{p.get('module')}: \"{p['support'][:120]}\"")
            elif p.get("cross_check"):
                bits.append(f"{p['module']} cross-check {p['cross_check']}")
            else:
                bits.append(f"{p.get('module')}: {p.get('source') or p.get('mapped')}")
        return self._say(turn, "explain", f"For \"{last.user_raw}\" I used {last.decided_by}. Evidence: " + " | ".join(bits), NA, decided="provenance of previous turn")

    def _say(self, turn, intent, text, status, decided="", answer=None, focus=None, prov=None, act=None):
        turn.intent = intent or turn.intent
        turn.response = text
        turn.status = status
        turn.decided_by = decided or turn.decided_by
        turn.answer = answer
        if prov:
            turn.provenance = prov
        if focus:
            self.state.focus.update({k: v for k, v in focus.items() if v})
            if focus.get("work"):
                wr = self.state.focus.setdefault("works_recent", [])
                if not wr or norm(wr[-1]) != norm(focus["work"]):
                    wr.append(focus["work"])
            it = focus.get("work") or focus.get("thing") or focus.get("place")
            if it:
                self.state.focus["it"] = it
            turn.focus = dict(self.state.focus)
        turn.act = act or ("answer" if status in (KNOWN, FALSE) and intent not in ("nonsense",) else "abstain" if status in (UNKNOWN, CONFLICT, UNCERTAIN) else "chitchat")
        return turn

    def _shadow(self, turn):
        ctx = [{"speaker": "user", "text": t.user_raw} for t in self.state.turns[-2:]]
        out, call = self.n11.interpret(turn.user_raw, ctx)
        turn.calls.append(call)
        live_act = getattr(turn, "act", "chitchat")
        if not call.ok:
            turn.shadow_n11 = {"ok": False, "error": call.error, "live_act": live_act}
            return
        r = call.response
        n11_ans = r.get("answer")
        agree_ans = None
        if turn.answer is not None and n11_ans is not None:
            agree_ans = norm(n11_ans) in norm(turn.answer) or norm(turn.answer) in norm(n11_ans)
        turn.shadow_n11 = {"ok": True, "n11_act": r.get("act"), "n11_answer": n11_ans, "live_act": live_act,
                           "act_agree": r.get("act") == live_act, "answer_agree": agree_ans,
                           "n11_clarify_target": r.get("clarify_target"), "n11_validator": r.get("validator"),
                           "n11_intents": r.get("intents"), "n11_unknowns": r.get("unknowns"), "used_for_decision": False}

    def _log(self, turn):
        try:
            rec = {"session": self.state.session_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **trace_dict(turn)}
            with open(self.log_dir / "sessions" / f"{self.state.session_id}.jsonl", "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            log.exception("log write failed")


def FE_norm(s):
    return norm(s)


def trace_dict(turn):
    d = turn.to_dict()
    d["act"] = getattr(turn, "act", None)
    d["modules_called"] = [c["module"] for c in d["calls"]]
    return d
