"""JARVIS-1 live front end: normalization, typo repair, reference resolution, intent + query
building. This is integration glue (rules over the real fact store), NOT NEURON-11.
NEURON-11 runs alongside in shadow mode only."""
from __future__ import annotations
import difflib, re
from collections import Counter, defaultdict

FUNCTION = set("""a an the and or but if of to in on at by for with from as is are was were be been being am do does did
done have has had having i you he she it we they me him her us them my your his its our their this that these those what
which who whom whose when where why how not no yes please hi hello hey thanks thank ok okay so just also too very can could
would should will shall may might must than then there here about into over under again ever never any some all both each
few more most other such only own same s t don isn didn wasn doesn aren weren won can't let me tell know whats who's what's
lol haha yo sup bye goodbye u ur r else besides also one anything something nothing""".split())

SLANG = {"u": "you", "ur": "your", "r": "are", "wat": "what", "wut": "what", "wht": "what", "whats": "what is", "what's": "what is",
         "who's": "who is", "whos": "who is", "pls": "please", "plz": "please", "thx": "thanks", "ty": "thanks", "abt": "about",
         "bc": "because", "cuz": "because", "dat": "that", "da": "the", "teh": "the", "im": "i am", "i'm": "i am", "wanna": "want to",
         "gonna": "going to", "dunno": "do not know", "idk": "i do not know", "capitol": "capital", "rite": "write", "wrot": "wrote",
         "writed": "wrote", "defien": "define", "deifne": "define", "wher": "where", "hw": "how", "hav": "have", "wen": "when", "waht": "what", "whoo": "who", "ppl": "people", "bout": "about", "tho": "though", "y": "why", "n": "and"}

PRONOUN_WORK = r"\b(it|that book|that one|this book|that|this)\b"
PRONOUN_PERSON = r"\b(he|she|him|her|they|them)\b"


def toks(s):
    return re.findall(r"[a-z0-9_\-']+", s.lower())


class Lexicon:
    def __init__(self, cards, slots):
        card_vocab = Counter()
        for c in cards:
            card_vocab.update(t for t in toks(c["text"]) if t.isalpha())
        for s in slots:
            card_vocab.update(t for t in toks(s) if t.isalpha())
        self.card_vocab = set(card_vocab)
        try:
            from nltk.corpus import wordnet as wn
            self.wn = {w.lower() for w in wn.all_lemma_names() if w.isalpha()}
            self._morphy = wn.morphy
        except Exception:
            self.wn = set()
            self._morphy = lambda w: None
        self.vocab = self.card_vocab | self.wn | FUNCTION
        self.by_first = defaultdict(list)
        for w in self.card_vocab:
            self.by_first[w[0]].append(w)
        self.wn_by_first = defaultdict(list)
        for w in self.wn:
            if 3 <= len(w) <= 14:
                self.wn_by_first[(w[0], len(w))].append(w)

    def known(self, w):
        if w in self.vocab or w.isdigit():
            return True
        try:
            return bool(self._morphy(w))   # inflections: books, lives, moons
        except Exception:
            return False

    def correct(self, w):
        if len(w) < 4 or not w.isalpha() or self.known(w):
            return w
        m = difflib.get_close_matches(w, [f for f in FUNCTION if f[0] == w[0] and len(f) >= 3], n=1, cutoff=0.75)
        if m:
            return m[0]
        m = difflib.get_close_matches(w, self.by_first.get(w[0], []), n=1, cutoff=0.78)
        if m:
            return m[0]
        pool = []
        for L in range(len(w) - 1, len(w) + 2):
            pool += self.wn_by_first.get((w[0], L), [])
        m = difflib.get_close_matches(w, pool, n=1, cutoff=0.8)
        if m:
            return m[0]
        # first-letter typo: try card vocab of any first letter
        allc = [x for x in self.card_vocab if abs(len(x) - len(w)) <= 1]
        m = difflib.get_close_matches(w, allc, n=1, cutoff=0.85)
        return m[0] if m else w


def normalize(raw, lex):
    s = raw.strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"([?!.])\1+", r"\1", s)
    corrections = []
    out = []
    # keep original casing for proper nouns where untouched
    for tok in re.findall(r"[A-Za-z0-9_\-']+|[^\sA-Za-z0-9_\-']", s):
        low = tok.lower()
        if low in SLANG:
            corrections.append((tok, SLANG[low])); out.append(SLANG[low]); continue
        if re.fullmatch(r"[a-z]+", low):
            # squash elongations: soooo -> so, hiii -> hi
            sq = re.sub(r"(.)\1{2,}", r"\1", low)
            if sq != low and lex.known(sq):
                corrections.append((tok, sq)); out.append(sq); continue
            c = lex.correct(low)
            if c != low:
                corrections.append((tok, c)); out.append(c); continue
        out.append(tok)
    text = " ".join(out)
    text = re.sub(r"\s+([?!.,;:])", r"\1", text).strip()
    unknown = [t for t in toks(text) if t.isalpha() and len(t) > 2 and not lex.known(t)]
    return text, corrections, unknown


# ---------------- intents ----------------
SMALLTALK = [
    ("greeting", r"^(hi|hello|hey|yo|sup|hiya|howdy|good (morning|afternoon|evening))\b[\s!.,?]*(jarvis)?[\s!.?]*$"),
    ("how_are_you", r"\bhow (are|r) (you|u)\b|\bhow'?s it going\b|\bwhat'?s up\b|\bhow are things\b"),
    ("thanks", r"^(thanks|thank you|thx|cheers|ty|nice|cool|great|awesome|perfect|ok|okay)\b[\s\w!.]{0,20}$"),
    ("bye", r"^(bye|goodbye|see (you|ya)|later|good ?night)\b"),
    ("identity", r"\b(who|what) are you\b|\byour name\b|\bwho made you\b|\bwhat can you do\b|\bhelp\b$"),
    ("sentience", r"\bare you (alive|conscious|sentient|real|human|self[- ]aware)\b|\bdo you (have feelings|feel|dream|think)\b"),
    ("laugh", r"^(lol|lmao|haha+|hehe|rofl|😂)+[\s!.]*$"),
    ("bored", r"\bi am bored\b|\bim bored\b|\bentertain me\b"),
]
JOKE = r"\b(tell|say|give|know)\b.*\b(joke|something funny|pun)\b|^joke\b|\bmake me laugh\b|\banother (one|joke)\b"


def classify_smalltalk(t):
    tl = t.lower().strip()
    if re.search(JOKE, tl):
        return "joke"
    for name, pat in SMALLTALK:
        if re.search(pat, tl):
            return name
    return None


NUMWORD = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12, "twenty": 20, "hundred": 100}
OPS = {"plus": "+", "minus": "-", "times": "*", "multiplied by": "*", "divided by": "/", "over": "/", "x": "*", "add": "+"}


def arithmetic(t):
    s = t.lower()
    s = re.sub(r"\b(what is|what's|whats|calculate|compute|how much is|solve|equals|=|\?)", " ", s)
    for k, v in OPS.items():
        s = re.sub(r"\b" + re.escape(k) + r"\b", f" {v} ", s)
    for k, v in NUMWORD.items():
        s = re.sub(r"\b" + k + r"\b", str(v), s)
    s = s.strip()
    if not re.fullmatch(r"[\d\s.+\-*/()^]+", s) or not re.search(r"\d\s*[-+*/^]\s*\(?\d", s):
        return None
    s = s.replace("^", "**")
    try:
        import ast
        node = ast.parse(s, mode="eval")
        for n in ast.walk(node):
            if not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)):
                return None
        v = eval(compile(node, "<calc>", "eval"), {"__builtins__": {}})
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return s, v
    except Exception:
        return None


# --------------- reference resolution ---------------
def resolve_references(text, focus):
    notes = []
    t = text
    tl = t.lower()
    # Elliptical follow-ups: "what about X?" "and X?" "how about X?" "X?" -> reuse template
    m = re.match(r"^(?:and |ok |okay |so )?(?:what|how) about (.+?)[?.!]*$", tl) or re.match(r"^and (?:what about |for )?(.+?)\?$", tl)
    if m and focus.get("template"):
        x = t[m.start(1):m.end(1)]
        new = focus["template"].replace("{X}", x)
        notes.append(f"ellipsis: reused previous question template {focus['template']!r} with {x!r}")
        return new, notes, None
    # "is that/he the same guy who wrote X?" -> same-author check against the focused work
    m = re.search(r"\b(?:is|was) (?:that|he|she|this|it|they) (?:the same (?:guy|person|author|writer|one)|the one) (?:who|that) (?:wrote|write) (.+?)(?: too| as well)?[?.!]*$", tl)
    if m:
        if focus.get("work"):
            notes.append(f"same-author reference: 'that/he' -> author of {focus['work']!r}")
            return f"did the same person write {focus['work']} and {m.group(1)}?", notes, None
        return t, notes, "person"
    # "both of those / both of them / those two" -> last two works discussed
    if re.search(r"\b(both of (those|them|these)|those two|these two|the two)\b", tl):
        ws = focus.get("works_recent") or []
        if len(ws) >= 2:
            t2 = re.sub(r"\b(both of (those|them|these)|those two|these two|the two)\b", f"both {ws[-2]} and {ws[-1]}", t, flags=re.I)
            t2 = re.sub(r"\b(are|were) both (.+?) and (.+?) by the same (writer|author|person)", r"did the same person write both \2 and \3", t2, flags=re.I)
            notes.append(f"plural reference -> {ws[-2]!r} and {ws[-1]!r}")
            return t2, notes, None
        return t, notes, "thing"
    # bare wh-word follow-up: "when?" "where?" -> wh + previous question minus its wh-word
    m = re.fullmatch(r"(when|where|why|how|who|what)\s*\??", tl.strip())
    if m and focus.get("last_question"):
        prev = re.sub(r"^(who|what|when|where|which|how)( is| was| did| does)?\s+", "", focus["last_question"].lower())
        notes.append(f"bare '{m.group(1)}?' expanded with previous question {focus['last_question']!r}")
        return f"{m.group(1)} {prev}", notes, None
    # Pronoun -> focus entity
    need = None
    if re.search(r"\b(he|she|him|her)\b", tl):
        if focus.get("person"):
            t2 = re.sub(r"\b(he|she|him|her)\b", focus["person"], t, flags=re.I)
            notes.append(f"pronoun he/she -> {focus['person']!r} (from earlier turn)")
            t = t2
        else:
            need = "person"
    tl = t.lower()
    if re.search(r"\b(it|that book|that one|this book)\b|^(who|what|when|where) (wrote|is|was|did|does) (that|this)\b", tl) and not re.search(r"\b(is it|it is|it's) (a|an)? ?(joke|true|real)\b", tl):
        target = focus.get("it") or focus.get("work") or focus.get("thing") or focus.get("place")
        if target:
            t = re.sub(r"\b(that book|that one|this book|it)\b", target, t, flags=re.I)
            t = re.sub(r"^((?:who|what|when|where) (?:wrote|is|was|did|does)) (that|this)\b", r"\1 " + target, t, flags=re.I)
            notes.append(f"pronoun it/that -> {target!r} (from earlier turn)")
        else:
            need = need or "thing"
    return t, notes, need
