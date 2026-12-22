"""NEURON-1 frozen analysis script. See PREREG.md. python3 run_neuron1.py"""
import sys, json, re, pickle, hashlib, random, datetime as dt
from pathlib import Path
import numpy as np, zstandard as zstd
sys.path.insert(0, "/workspace/jarvis_kaggle")
from model.memory_rag import tokenize
from rank_bm25 import BM25Okapi

OUT = Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)
Z = zstd.ZstdCompressor(level=19)
def zb(b): return len(Z.compress(b))
QTY = [("frequency drift", "kHz", lambda r: f"{r.uniform(0.5, 3):.2f}"),
       ("T1", "us", lambda r: f"{r.uniform(40, 300):.1f}"),
       ("T2", "us", lambda r: f"{r.uniform(20, 200):.1f}"),
       ("readout error", "%", lambda r: f"{r.uniform(0.5, 5):.2f}")]
DEVS = ["ibm_fez", "ibm_torino", "ibm_kyiv", "ibm_sherbrooke"]
D0 = dt.date(2026, 1, 1)
N1 = N2 = 1000
NQ = 300

# ---------------- data ----------------
def gen(seed):
    r = random.Random(seed)
    base = [f"Q{i}" for i in range(120)]
    ents = base + [f"Q{i}b" for i in range(0, 120, 6)]  # near-duplicate names
    dev = {e: r.choice(DEVS) for e in ents}
    sh = ents[:]; r.shuffle(sh)
    partner = {}
    for a, b in zip(sh[::2], sh[1::2]): partner[a] = b; partner[b] = a
    eps, keys = [], set()
    def mk(phase):
        t = r.random()
        day = r.randrange(0, 150) + (150 if phase == 2 else 0)
        date = (D0 + dt.timedelta(day)).isoformat()
        src = f"run_{r.randrange(10000):04d}"
        if t < 0.70:
            e = r.choice(ents); qi = r.randrange(4)
            # near-duplicate distractor: same entity/qty on adjacent day
            if eps and r.random() < 0.3:
                m = [x for x in eps if x["type"] == "meas"]
                if m: p = r.choice(m); e, qi = p["ent"], p["qi"]; date = (dt.date.fromisoformat(p["date"]) + dt.timedelta(r.choice([-1, 1]))).isoformat()
            k = (e, qi, date)
            if k in keys: return None
            keys.add(k)
            q, u, f = QTY[qi]
            return dict(type="meas", ent=e, dev=dev[e], qi=qi, val=f(r), date=date, src=src, recal=r.choice(["no", "yes"]))
        elif t < 0.90:
            e = r.choice(ents)
            return dict(type="rel", ent=e, dev=dev[e], part=partner[e], val=f"{-r.uniform(2, 60):.1f}", date=date, src=src)
        else:
            return dict(type="cal", dev=r.choice(DEVS), date=date, src=src)
    for ph, n in ((1, N1), (2, N2)):
        c = 0
        while c < n:
            x = mk(ph)
            if x: x["ph"] = ph; eps.append(x); c += 1
    for i, x in enumerate(eps): x["id"] = i
    return eps, ents, dev, partner

def text(x):
    if x["type"] == "meas":
        q, u, _ = QTY[x["qi"]]
        rc = "no recalibration since previous" if x["recal"] == "no" else "recalibrated since previous"
        return f"On {x['date']} qubit {x['ent']} on {x['dev']} had {q} {x['val']} {u} ({rc}; source {x['src']})."
    if x["type"] == "rel":
        return f"On {x['date']} qubit {x['ent']} on {x['dev']} was coupled to {x['part']} with ZZ {x['val']} kHz (source {x['src']})."
    return f"On {x['date']} {x['dev']} was recalibrated (source {x['src']})."

RM = re.compile(r"On (\S+) qubit (\S+) on (\S+) had (.+?) ([-\d.]+) (\S+) \(")
RR = re.compile(r"On (\S+) qubit (\S+) on (\S+) was coupled to (\S+) ")

# ---------------- queries ----------------
def queries(eps, partner, seed):
    r = random.Random(seed + 999)
    meas = [x for x in eps if x["type"] == "meas"]
    Q = []
    for x in r.sample(meas, NQ):
        Q.append(dict(kind="exact", ent=x["ent"], qi=x["qi"], date=x["date"], gold=x["val"]))
    for x in r.sample([m for m in meas if m["ph"] == 1], NQ):
        Q.append(dict(kind="retention", ent=x["ent"], qi=x["qi"], date=x["date"], gold=x["val"]))
    rel_ents = sorted({x["ent"] for x in eps if x["type"] == "rel"} | {x["part"] for x in eps if x["type"] == "rel"})
    for e in r.choices(rel_ents, k=NQ):
        Q.append(dict(kind="relation", ent=e, gold=partner[e]))
    two = [m for m in meas if m["ent"] in rel_ents and partner[m["ent"]] in rel_ents]
    for x in r.sample(two, min(NQ, len(two))):
        Q.append(dict(kind="2hop", ent=partner[x["ent"]], qi=x["qi"], date=x["date"], gold=x["val"]))
    groups = {}
    for m in meas: groups.setdefault((m["ent"], m["qi"]), set()).add(m["val"])
    amb = [k for k, v in groups.items() if len(v) > 1]
    for k in r.choices(amb, k=NQ):
        Q.append(dict(kind="ambiguous", ent=k[0], qi=k[1], date=None, gold="AMBIG"))
    return Q

def qtext(q):
    if q["kind"] == "relation": return f"Which qubit was coupled to {q['ent']}?"
    d = f" on {q['date']}" if q["date"] else ""
    return f"What was the {QTY[q['qi']][0]} of qubit {q['ent']}{d}?"

# ---------------- shared reader for text systems ----------------
def read_meas(texts, ent, qi, date):
    vals = []
    for t in texts:
        m = RM.match(t)
        if m and m.group(2) == ent and m.group(4) == QTY[qi][0] and (date is None or m.group(1) == date):
            vals.append(m.group(5))
    if not vals: return None
    if len(set(vals)) > 1: return "AMBIG"
    return vals[0]

def read_rel(texts, ent):
    ps = []
    for t in texts:
        m = RR.match(t)
        if m and m.group(2) == ent: ps.append(m.group(4))
        if m and m.group(4) == ent: ps.append(m.group(2))
    if not ps: return None
    return ps[0] if len(set(ps)) == 1 else "AMBIG"

class TextSys:
    """retrieve(query_text, kind) -> list of texts"""
    def answer(self, q):
        if q["kind"] == "relation": return read_rel(self.retrieve(qtext(q), "rel"), q["ent"])
        if q["kind"] == "2hop":
            p = read_rel(self.retrieve(f"Which qubit was coupled to {q['ent']}?", "rel"), q["ent"])
            if p in (None, "AMBIG"): return None
            q2 = dict(q, ent=p, kind="exact"); return read_meas(self.retrieve(qtext(q2), "meas"), p, q["qi"], q["date"])
        return read_meas(self.retrieve(qtext(q), "meas"), q["ent"], q["qi"], q["date"])

class Grep(TextSys):
    name = "1_zstd_grep"
    def __init__(s, T): s.T = T; s.bytes = zb("\n".join(T).encode())
    def retrieve(s, qt, kind): return s.T

class RAG(TextSys):
    name = "2_tfidf_svd_rag"
    def __init__(s, T, dim=128, k=5):
        s.T, s.k = T, k
        toks = [tokenize(t) for t in T]
        vocab = sorted({w for t in toks for w in t}); s.vi = {w: i for i, w in enumerate(vocab)}
        X = np.zeros((len(T), len(vocab)), np.float32)
        for i, t in enumerate(toks):
            for w in t: X[i, s.vi[w]] += 1
        df = (X > 0).sum(0); s.idf = np.log((1 + len(T)) / (1 + df)) + 1
        X = X * s.idf; X /= np.linalg.norm(X, axis=1, keepdims=True)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        s.P = Vt[:dim].T.astype(np.float16)
        E = (X @ s.P.astype(np.float32)); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        s.E = E.astype(np.float16)
        s.bytes = zb("\n".join(T).encode()) + s.E.nbytes + s.P.nbytes + zb("\n".join(vocab).encode())
    def retrieve(s, qt, kind):
        v = np.zeros(len(s.vi), np.float32)
        for w in tokenize(qt):
            if w in s.vi: v[s.vi[w]] += 1
        v = v * s.idf; e = v @ s.P.astype(np.float32); e /= np.linalg.norm(e) + 1e-9
        sc = s.E.astype(np.float32) @ e
        return [s.T[i] for i in np.argsort(-sc)[:s.k]]

class Router(TextSys):
    """JARVIS pack router: keyword pack routing then BM25 (memory_rag.tokenize) within pack, k=5."""
    name = "3_jarvis_pack_router"
    def __init__(s, T, k=5):
        s.k = k; s.packs = {}
        for t in T:
            p = "rel" if " coupled to " in t else ("cal" if "recalibrated (" in t else "meas")
            s.packs.setdefault(p, []).append(t)
        s.bm = {p: BM25Okapi([tokenize(t) for t in v]) for p, v in s.packs.items()}
        s.bytes = zb("\n".join(T).encode()) + sum(zb(pickle.dumps((b.doc_freqs, b.idf, b.doc_len))) for b in s.bm.values())
    KW = {"rel": ["coupled", "partner", "zz"], "meas": ["frequency", "t1", "t2", "readout", "drift"], "cal": ["recalibrated"]}
    def retrieve(s, qt, kind):
        tk = tokenize(qt)
        p = max(s.KW, key=lambda k: sum(w in tk for w in s.KW[k]))  # route on keywords only
        sc = s.bm[p].get_scores(tk); return [s.packs[p][i] for i in np.argsort(-sc)[:s.k]]

class HDC:
    name = "4_hdc_10k"
    D = 10000
    def __init__(s, eps, seed):
        s.seed = seed; s.cache = {}
        s.roles = {r: s.vec("ROLE:" + r) for r in ["type", "ent", "dev", "qty", "val", "date", "part"]}
        s.eps = eps
        M = np.stack([s.encode(x) for x in eps]).astype(np.int8)
        s.M = M.astype(np.float32)
        s.vals = sorted({x["val"] for x in eps if "val" in x}); s.ents = sorted({x.get("ent") for x in eps if x.get("ent")})
        s.V = np.stack([s.vec("val:" + v) for v in s.vals]).astype(np.float32)
        s.EV = np.stack([s.vec("ent:" + e) for e in s.ents]).astype(np.float32)
        # bytes: packed bipolar episode vectors + cleanup codebook labels (item vectors regenerated from seed)
        s.bytes = len(np.packbits(M > 0)) + zb("\n".join(s.vals + s.ents + DEVS).encode())
    def vec(s, key):
        if key not in s.cache:
            h = int(hashlib.sha256(f"{s.seed}:{key}".encode()).hexdigest()[:8], 16)
            s.cache[key] = np.random.default_rng(h).choice(np.array([-1, 1], np.int8), s.D)
        return s.cache[key]
    def fields(s, x):
        f = {"type": x["type"], "date": x["date"], "dev": x["dev"]}
        if x["type"] == "meas": f.update(ent=x["ent"], qty=str(x["qi"]), val=x["val"])
        if x["type"] == "rel": f.update(ent=x["ent"], part=x["part"], val=x["val"])
        return f
    def encode(s, x):
        acc = sum(s.roles[k].astype(np.int32) * s.vec(f"{k if k not in ('ent','part') else 'ent'}:{v}" if k != 'val' else 'val:' + v) for k, v in s.fields(x).items())
        acc = acc + s.vec("TIE").astype(np.int32) * (acc == 0)
        return np.sign(acc).astype(np.int8)
    def probe(s, f):
        acc = sum(s.roles[k].astype(np.int32) * s.vec(f"{'ent' if k in ('ent','part') else k}:{v}") for k, v in f.items())
        return acc.astype(np.float32)
    def meas(s, ent, qi, date):
        f = {"type": "meas", "ent": ent, "qty": str(qi)}
        if date: f["date"] = date
        sc = s.M @ s.probe(f) / s.D; best = sc.max()
        if best < 0.25 * len(f) / 7: return None
        top = np.where(sc >= best - 0.02)[0] if date else np.where(sc >= 0.8 * best)[0]
        vals = {s.vals[int(np.argmax(s.V @ (s.M[i] * s.roles["val"])))] for i in top}
        return vals.pop() if len(vals) == 1 else "AMBIG"
    def rel(s, ent):
        out = set()
        for role in ("ent", "part"):
            sc = s.M @ s.probe({"type": "rel", role: ent}) / s.D; i = int(np.argmax(sc))
            if sc[i] < 0.25 * 2 / 7: continue
            other = "part" if role == "ent" else "ent"
            out.add(s.ents[int(np.argmax(s.EV @ (s.M[i] * s.roles[other])))])
        out.discard(ent)
        if not out: return None
        return out.pop() if len(out) == 1 else "AMBIG"
    def answer(s, q):
        if q["kind"] == "relation": return s.rel(q["ent"])
        if q["kind"] == "2hop":
            p = s.rel(q["ent"]); return None if p in (None, "AMBIG") else s.meas(p, q["qi"], q["date"])
        return s.meas(q["ent"], q["qi"], q["date"])

class Neuron:
    """A: exact episodic store as schema residual columns (zstd). B: schema table + coupling graph.
    C: per-device-cluster adapter index entity->A rows. Every answer cites an A row id."""
    name = "5_neuron_hybrid"
    def __init__(s, eps, raw_texts):
        schemas = sorted({(x["type"], x.get("qi", -1)) for x in eps}); s.sid = {k: i for i, k in enumerate(schemas)}
        s.ent = sorted({x.get("ent") or "" for x in eps} | {x.get("part") or "" for x in eps}); ei = {e: i for i, e in enumerate(s.ent)}
        cols = dict(schema=[], ent=[], dev=[], day=[], val=[], recal=[], src=[], part=[])
        for x in eps:
            cols["schema"].append(s.sid[(x["type"], x.get("qi", -1))]); cols["ent"].append(ei[x.get("ent") or ""])
            cols["dev"].append(DEVS.index(x["dev"])); cols["day"].append((dt.date.fromisoformat(x["date"]) - D0).days)
            cols["val"].append(x.get("val", "")); cols["recal"].append(1 if x.get("recal") == "yes" else 0)
            cols["src"].append(int(x["src"].split("_")[1])); cols["part"].append(ei[x.get("part") or ""])
        s.A = cols
        packed = b"".join(np.array(cols[c], np.int32).tobytes() for c in ["schema", "ent", "dev", "day", "recal", "src", "part"]) + "\n".join(cols["val"]).encode()
        bA = zb(packed) + zb(pickle.dumps((schemas, s.ent, DEVS)))
        # B: graph of couplings (edge -> supporting A rows) ; schema table counted in A
        s.G = {}
        for i, x in enumerate(eps):
            if x["type"] == "rel":
                s.G.setdefault(x["ent"], {}).setdefault(x["part"], []).append(i); s.G.setdefault(x["part"], {}).setdefault(x["ent"], []).append(i)
        bB = zb(pickle.dumps({k: sorted(v) for k, v in s.G.items()}))
        # C: adapters per device cluster: entity -> rows
        s.C = {}
        for i, x in enumerate(eps):
            if x.get("ent"): s.C.setdefault(x["dev"], {}).setdefault(x["ent"], []).append(i)
        bC = zb(pickle.dumps(s.C))
        s.bytes, s.parts = bA + bB + bC, dict(A=bA, B=bB, C=bC)
        s.recon_errors = sum(text(s.reconstruct(i)) != raw_texts[i] for i in range(len(eps)))
        s.edev = {e: d for d, m in s.C.items() for e in m}
    def reconstruct(s, i):
        A = s.A; inv = {v: k for k, v in s.sid.items()}; typ, qi = inv[A["schema"][i]]
        x = dict(type=typ, dev=DEVS[A["dev"][i]], date=(D0 + dt.timedelta(A["day"][i])).isoformat(), src=f"run_{A['src'][i]:04d}")
        if typ == "meas": x.update(ent=s.ent[A["ent"][i]], qi=qi, val=A["val"][i], recal="yes" if A["recal"][i] else "no")
        if typ == "rel": x.update(ent=s.ent[A["ent"][i]], part=s.ent[A["part"][i]], val=A["val"][i])
        return x
    def meas(s, ent, qi, date):
        d = s.edev.get(ent)
        if d is None: return None
        rows = [i for i in s.C[d][ent] if s.A["schema"][i] == s.sid.get(("meas", qi))]
        rows = [i for i in rows if date is None or s.reconstruct(i)["date"] == date]
        if not rows: return None
        vals = {s.A["val"][i] for i in rows}  # cited from A
        return vals.pop() if len(vals) == 1 else "AMBIG"
    def rel(s, ent):
        p = list(s.G.get(ent, {}))
        if not p: return None
        return p[0] if len(p) == 1 else "AMBIG"
    answer = HDC.answer

# ---------------- run ----------------
def evaluate(sys_, Q):
    res = {}
    for q in Q:
        a = sys_.answer(q)
        ok = (a == q["gold"]) or (q["gold"] == "AMBIG" and a == "AMBIG")
        fm = a is not None and not ok and not (a == "AMBIG")
        r = res.setdefault(q["kind"], [0, 0, 0]); r[0] += ok; r[1] += fm; r[2] += 1
    return res

def main():
    seeds = [0, 1, 2, 3, 4]; rows = []
    for seed in seeds:
        eps, ents, dev, partner = gen(seed); T = [text(x) for x in eps]
        Q = queries(eps, partner, seed)
        n_facts = sum(x["type"] in ("meas", "rel") for x in eps)
        for S in [lambda: Grep(T), lambda: RAG(T), lambda: Router(T), lambda: HDC(eps, seed), lambda: Neuron(eps, T)]:
            s = S(); res = evaluate(s, Q)
            acc = {k: v[0] / v[2] for k, v in res.items()}
            fm = sum(v[1] for v in res.values()) / sum(v[2] for v in res.values())
            correct = acc["exact"] * n_facts
            row = dict(seed=seed, system=s.name, bytes=s.bytes, n_facts=n_facts, bytes_per_correct_fact=s.bytes / correct if correct else float("inf"),
                       **{f"acc_{k}": v for k, v in acc.items()}, false_memory=fm)
            if isinstance(s, Neuron): row.update(recon_errors=s.recon_errors, **{f"bytes_{k}": v for k, v in s.parts.items()})
            rows.append(row); print(json.dumps(row), flush=True)
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1))
    # aggregate + H1
    names = sorted({r["system"] for r in rows}); agg = {}
    for n in names:
        rs = [r for r in rows if r["system"] == n]
        agg[n] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if isinstance(rs[0][k], (int, float)) and k != "seed"}
        agg[n].update({k + "_sd": float(np.std([r[k] for r in rs])) for k in ["bytes_per_correct_fact", "false_memory", "acc_exact"]})
    by = lambda n, s: next(r for r in rows if r["system"] == n and r["seed"] == s)
    wins = sum(by("5_neuron_hybrid", s)["bytes_per_correct_fact"] < min(by("2_tfidf_svd_rag", s)["bytes_per_correct_fact"], by("4_hdc_10k", s)["bytes_per_correct_fact"]) for s in seeds)
    fm_ok = agg["5_neuron_hybrid"]["false_memory"] <= min(agg["2_tfidf_svd_rag"]["false_memory"], agg["4_hdc_10k"]["false_memory"]) + 0.01
    vs_grep = sum(by("5_neuron_hybrid", s)["bytes_per_correct_fact"] < by("1_zstd_grep", s)["bytes_per_correct_fact"] for s in seeds)
    verdict = dict(H1_seed_wins=wins, H1_false_memory_ok=bool(fm_ok), H1="SUPPORTED" if wins >= 4 and fm_ok else "NOT SUPPORTED", secondary_neuron_beats_grep_seeds=vs_grep)
    (OUT / "summary.json").write_text(json.dumps(dict(agg=agg, verdict=verdict), indent=1))
    (OUT / "run_meta.json").write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seeds=seeds, when=dt.datetime.now().isoformat())))
    print(json.dumps(verdict, indent=1))
    for n in names: print(n, {k: round(v, 3) for k, v in agg[n].items()})

if __name__ == "__main__": main()
