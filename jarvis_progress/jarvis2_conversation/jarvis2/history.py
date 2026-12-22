"""Verified history cards (extracted with support quotes from local public-domain texts) and a
relation-aware matcher. Relation direction is explicit: a card (subject, relation, value) never
answers a question that asks the relation of its VALUE (reversed-relation guard)."""
import json, re
from pathlib import Path

CARDS = Path(__file__).resolve().parent.parent / "knowledge" / "history_cards.jsonl"
PERSON_RELS = {"desc", "born", "died", "father", "son", "tutor", "mother", "pupil", "grandfather", "grandson", "began_reign", "inaugurated",
               "elected", "exiled_to", "first_defeat", "death", "crowned_where", "crowned_when", "age_king", "death_age", "sole_ruler", "reign", "era"}
GROUPS = {"bolsheviks", "senators", "the bolsheviks"}
INVERSE = {"son": "father", "father": "son", "tutor": "pupil", "pupil": "tutor", "grandfather": "grandson", "grandson": "grandfather"}


def detect_relations(q):
    """ordered candidate relations for a question (most specific first)."""
    ql = q.lower()
    R = []
    def add(*rs):
        for r in rs:
            if r not in R:
                R.append(r)
    if re.search(r"\b(son|sons)\b", ql): add("son")
    if re.search(r"\b(father|dad)\b", ql): add("father")
    if re.search(r"\b(mother|mom|mum)\b", ql): add("mother")
    if re.search(r"\bgrandfather|grandpa\b", ql): add("grandfather")
    if re.search(r"\bgrandson\b", ql): add("grandson")
    if re.search(r"\b(student|pupil)\b|\bwho did \S+ (tutor|teach)\b", ql): add("pupil")
    if re.search(r"\bwho (taught|teach|tutored)\b", ql): add("tutor")
    if re.search(r"\btutor\b|\bteacher\b", ql) and "pupil" not in R: add("tutor")
    if re.search(r"\bborn\b", ql): add("born")
    if re.search(r"\b(die|died|death)\b", ql):
        add("died", "death", "death_age") if not re.search(r"\bwho (died|was killed)\b|how many", ql) else None
    if re.search(r"\bwho (died|was killed|was slain)\b", ql): add("who_died")
    if re.search(r"\bhow many\b.*\b(died|dead|killed)\b", ql): add("deaths")
    if re.search(r"\binaugurat", ql): add("inaugurated")
    if re.search(r"\belected\b", ql): add("elected")
    if re.search(r"\bcrowned\b", ql): add("crowned_where" if ql.startswith("where") else "crowned_when")
    if re.search(r"\bexiled?\b", ql): add("exiled_to")
    if re.search(r"\bfirst defeat\b", ql): add("first_defeat")
    if re.search(r"\b(start(ed)? ruling|begin (his |her )?reign|began (to )?reign|start(ed)? (his |her )?reign|come to the throne|start(ed)? to rule)\b", ql): add("began_reign")
    if re.search(r"\bwhen did .+ (rule|reign)\b|\bhow long did .* (rule|reign)\b", ql): add("began_reign", "desc", "reign")
    if re.search(r"\bhow long\b.*\b(queen|king|reign|rule)\b", ql): add("reign")
    if re.search(r"\bhow old\b.*\b(king|queen|throne)\b", ql): add("age_king")
    if re.search(r"\bhow old\b.*\bpresident\b", ql): add("min_age")
    if re.search(r"\bhow long\b.*\bterm\b", ql): add("term")
    if re.search(r"\bhow many\b", ql): add("count")
    if re.search(r"\bsole ruler\b", ql): add("sole_ruler")
    if re.search(r"\b(led|lead|leader|leads)\b", ql): add("who_led")
    if re.search(r"\b(beat|defeated|defeat)\b", ql) and "first_defeat" not in R: add("who_defeated")
    if re.search(r"\bwho won\b|\bwon at\b|\bvictor\b", ql): add("who_won")
    if re.search(r"\bwho lost\b|\blost at\b", ql): add("who_lost")
    if re.search(r"\bbuilt|build\b", ql): add("who_built")
    if re.search(r"\binvent", ql): add("who_invented")
    if re.search(r"\bwho made\b|\bmade the\b", ql): add("who_made")
    if re.search(r"\bconquer", ql): add("who_conquered", "who")
    if re.search(r"^who\b.*\b(took|take|captured?|stormed?|seized?)\b", ql): add("who")
    if re.search(r"\b(formed|came up with|plotted|planned|organi[sz]ed)\b", ql): add("who_formed")
    if re.search(r"\bhistorian\b|\bwho wrote the history\b", ql): add("historian")
    if re.search(r"\bwhat did .+ do (to|against|with)\b|\battack", ql): add("who_attacked")
    if re.search(r"\b(parts?|divided)\b", ql): add("count")
    spec = list(R)
    if re.search(r"^(when|what year|which year|what date)\b|\bwhat year\b|\bwhen (was|did|is)\b|\bwhat century\b", ql):
        add("when", "era", "began_reign", "crowned_when", "sole_ruler")
    if re.search(r"^where\b", ql): add("where", "crowned_where", "exiled_to")
    if re.search(r"^(who|whom)\b", ql): add("who")
    if re.search(r"^(who|what) (was|were|is) [a-z]|\btell me about\b|\bwho .* anyway\b|\bfamous for\b|\bknown for\b", ql): add("desc")
    return R, spec


TIME_RX = re.compile(r"\d{3,4}|\bcentury\b|\bday\b|\bB\.C\.", re.I)


class History:
    def __init__(self, path=CARDS):
        self.cards = [json.loads(l) for l in open(path)] if Path(path).exists() else []
        self.persons = set()
        for c in self.cards:
            if c["relation"] in PERSON_RELS:
                self.persons |= set(c["aliases"])
        self.aliases = sorted({a for c in self.cards for a in c["aliases"]}, key=len, reverse=True)

    def mentions(self, ql):
        found, taken = [], ql
        for a in self.aliases:
            if re.search(rf"\b{re.escape(a)}('s|s'|'|s)?\b", taken):
                found.append(a)
                taken = re.sub(rf"\b{re.escape(a)}\b", " ", taken)
        return found

    def answer(self, q):
        """-> (kind, card, info) ; kind in answer | reversed | known_subject | None"""
        ql = q.lower().replace("’", "'")
        ql = re.sub(r"[?!.]+$", "", ql).strip()
        rels, spec = detect_relations(ql)
        if spec:
            rels = spec
        ments = self.mentions(ql)
        if not ments:
            return None, None, {"rels": rels}
        is_time = bool(re.search(r"^(when|what year|which year)\b|\bwhat year\b|\bwhen\b", ql))
        cands = [c for c in self.cards if set(c["aliases"]) & set(ments)]
        for r in rels:
            hits = [c for c in cands if c["relation"] == r]
            if is_time:
                hits = [c for c in hits if TIME_RX.search(c["value"]) or c["relation"] in ("crowned_when",)] or \
                       ([c for c in cands if c["relation"] == "desc" and re.search(r"\d{3,4}", c["value"])] if r == "desc" else [])
            if hits:
                # prefer the card whose alias is the longest mention (most specific)
                hits.sort(key=lambda c: -max(len(a) for a in c["aliases"] if a in ments))
                return "answer", hits[0], {"rels": rels, "mentions": ments}
        # reversed relation: question asks REL of X but X is only the VALUE of such a card
        for r in rels:
            if r in INVERSE or r in ("who_led", "who", "who_conquered"):
                for c in self.cards:
                    if c["relation"] == r and any(re.search(rf"\b{re.escape(m)}\b", c["value"].lower()) for m in ments) and not (set(c["aliases"]) & set(ments)):
                        return "reversed", c, {"rels": rels, "mentions": ments}
        return "known_subject", cands[0] if cands else None, {"rels": rels, "mentions": ments}
