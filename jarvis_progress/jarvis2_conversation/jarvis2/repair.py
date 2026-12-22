"""Phrase-level typo repair against LICENSED local names only (titles, authors, history aliases,
learned subjects). Never invents words: a window is only replaced by a phrase that exists locally."""
import difflib, re

ALIASES = {"huck finn": "huckleberry finn", "alice in wonderland": "alice's adventures in wonderland",
           "sherlock holmes": "the adventures of sherlock holmes", "tom sawyer": "the adventures of tom sawyer",
           "decline and fall": "decline and fall of the roman empire", "jane eyre": "jane eyre"}


def short_title(w):
    w = re.split(r"[;:]| — |\. ", w)[0].strip().lower()
    return re.sub(r"^(the|a|an) ", "", w) if len(w.split()) > 2 else w


class PhraseRepair:
    def __init__(self, phrases, lex):
        self.lex = lex
        ph = set()
        for p in phrases:
            p = re.sub(r"[^a-z0-9' \-]", " ", p.lower()); p = re.sub(r"\s+", " ", p).strip()
            if len(p) >= 5 and 1 <= len(p.split()) <= 6:
                ph.add(p)
        ph |= set(ALIASES)
        self.by_n = {}
        for p in ph:
            self.by_n.setdefault(len(p.split()), []).append(p)
        self.words = {w for p in ph for w in p.split() if w.isalpha() and len(w) >= 3}

    def repair(self, text):
        toks = text.split()
        low = [re.sub(r"[^a-z0-9'\-]", "", t.lower()) for t in toks]
        fixes, i, out = [], 0, []
        while i < len(toks):
            done = False
            for n in range(min(6, len(toks) - i), 1, -1):
                win = " ".join(low[i:i + n])
                if not win or win in self.by_n.get(n, []):
                    continue
                unknown = [w for w in low[i:i + n] if w.isalpha() and not self.lex.known(w)]
                if not unknown:
                    continue
                for m in (n, n - 1, n + 1):
                    cands = self.by_n.get(m, [])
                    best = difflib.get_close_matches(win, cands, n=1, cutoff=0.84)
                    if best:
                        tail = re.sub(r"[a-zA-Z0-9'\-]+", "", toks[i + n - 1])
                        out.append(best[0] + tail); fixes.append((" ".join(toks[i:i + n]), best[0]))
                        i += n; done = True; break
                if done:
                    break
            if not done:
                out.append(toks[i]); i += 1
        text2 = " ".join(out)
        for a, b in ALIASES.items():
            if a != b and re.search(r"\b" + re.escape(a) + r"\b", text2.lower()):
                text2 = re.sub(r"\b" + re.escape(a) + r"\b", b, text2, flags=re.I); fixes.append((a, b))
        return text2, fixes
