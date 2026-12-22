"""Amendment 1 arms: CAM (+2 ablations) and exploratory MPS. Imports frozen generator/queries/reader."""
import json, pickle, random, copy, hashlib, datetime as dt
import numpy as np
from run_neuron1 import gen, text, queries, qtext, read_meas, read_rel, evaluate, Grep, Neuron, RAG, zb, OUT, D0, QTY, NQ
from model.memory_rag import tokenize

class CAM:
    def __init__(s, eps, T, rag, dynamic=True, spread=True, seed=0):
        s.name = "6_cam" + ("" if dynamic and spread else ("_static" if spread else "_nospread"))
        s.T, s.dyn, s.spread = T, dynamic, spread
        s.layers = {"L1": [i for i, x in enumerate(eps) if x["ph"] == 1], "L3": [i for i, x in enumerate(eps) if x["ph"] == 2]}
        s.L0 = {}
        for i, x in enumerate(eps):
            for e in {x.get("ent"), x.get("part")} - {None}: s.L0.setdefault(e, []).append(i)
        s.ents = sorted(s.L0); s.ei = {e: k for k, e in enumerate(s.ents)}
        # coords: 12-d from the RAG TF-IDF/SVD embeddings, averaged per entity cluster
        E = rag.E.astype(np.float32)[:, :12]
        s.X = np.stack([E[s.L0[e]].mean(0) for e in s.ents]); s.X /= np.linalg.norm(s.X, axis=1, keepdims=True) + 1e-9
        s.W = {}
        for x in eps:
            if x["type"] == "rel":
                k = tuple(sorted((x["ent"], x["part"]))); s.W[k] = s.W.get(k, 0) + 1.0
        s.read = 0
    def nbrs(s, e):
        return [(b if a == e else a, w) for (a, b), w in s.W.items() if e in (a, b)]
    def activate(s, ent):
        if ent not in s.L0: return []
        act = {ent: 1.0}
        if s.spread:
            for n, w in s.nbrs(ent): act[n] = act.get(n, 0) + 0.5 * min(w, 1.0)
            xe = s.X[s.ei[ent]]
            for n in list(act):
                if n != ent: act[n] *= 0.5 + 0.5 * max(0.0, float(s.X[s.ei[n]] @ xe))
        ids = sorted({i for n, a in act.items() if a >= 0.25 for i in s.L0[n]})
        s.read += sum(len(s.T[i]) for i in ids)
        return [s.T[i] for i in ids], act
    def answer(s, q):
        r = s.activate(q["ent"])
        if not r: return None
        texts, act = r
        if q["kind"] == "relation": return read_rel(texts, q["ent"])
        if q["kind"] == "2hop":
            p = read_rel(texts, q["ent"])
            return None if p in (None, "AMBIG") else read_meas(texts, p, q["qi"], q["date"])
        return read_meas(texts, q["ent"], q["qi"], q["date"])
    def learn(s, Qtr):
        for q in Qtr:
            r = s.activate(q["ent"])
            if not r: continue
            co = [n for n, a in r[1].items() if a >= 0.25]
            for n in co:
                if n == q["ent"]: continue
                a, b = s.ei[q["ent"]], s.ei[n]; m = (s.X[a] + s.X[b]) / 2
                s.X[a] += 0.05 * (m - s.X[a]); s.X[b] += 0.05 * (m - s.X[b])
                k = tuple(sorted((q["ent"], n))); s.W[k] = s.W.get(k, 0) + 0.1
    def score(s, Q):
        res = evaluate(s, Q); return sum(v[0] for v in res.values()) / sum(v[2] for v in res.values())
    def sandbox(s, Qval):
        base = s.score(Qval); kept = []
        for thr in [0.5, 1.05, 1.5]:
            W0 = copy.deepcopy(s.W); s.W = {k: w for k, w in W0.items() if w >= thr}
            sc = s.score(Qval)
            if sc > base: base = sc; kept.append(thr)
            else: s.W = W0
        return kept
    @property
    def bytes(s):
        return zb("\n".join(s.T).encode()) + s.X.astype(np.float16).nbytes + zb(pickle.dumps(s.W)) + zb(pickle.dumps(s.L0))

def mps_arm(eps, chis=(4, 16, 64)):
    meas = [x for x in eps if x["type"] == "meas"]
    ents = sorted({x["ent"] for x in meas}); ei = {e: i for i, e in enumerate(ents)}
    days = sorted({x["date"] for x in meas}); di = {d: i for i, d in enumerate(days)}
    Tn = np.zeros((len(ents), 4, len(days)))
    for x in meas: Tn[ei[x["ent"]], x["qi"], di[x["date"]]] = float(x["val"])
    out = []
    for chi in chis:
        A = Tn.reshape(len(ents), -1); U, S, Vt = np.linalg.svd(A, full_matrices=False); r1 = min(chi, len(S))
        G1 = U[:, :r1]; R = (np.diag(S[:r1]) @ Vt[:r1]).reshape(r1 * 4, len(days))
        U2, S2, V2 = np.linalg.svd(R, full_matrices=False); r2 = min(chi, len(S2))
        G2 = U2[:, :r2]; G3 = np.diag(S2[:r2]) @ V2[:r2]
        rec = (G1 @ (G2 @ G3).reshape(r1, -1)).reshape(Tn.shape)
        nbytes = 2 * (G1.size + G2.size + G3.size) + zb("\n".join(ents + days).encode())
        ok = 0
        for x in meas:
            v = rec[ei[x["ent"]], x["qi"], di[x["date"]]]; nd = len(x["val"].split(".")[1])
            ok += f"{v:.{nd}f}" == x["val"]
        out.append(dict(chi=chi, bytes=nbytes, exact_recall=ok / len(meas), n=len(meas)))
    return out

def main():
    rows = []
    for seed in range(5):
        eps, ents, dev, partner = gen(seed); T = [text(x) for x in eps]; Q = queries(eps, partner, seed)
        Qx = queries(eps, partner, seed + 50); Qtr, Qval = Qx[:: 2][:300], Qx[1:: 2][:200]
        n_facts = sum(x["type"] in ("meas", "rel") for x in eps)
        rag = RAG(T)
        cands = [CAM(eps, T, rag, True, True), CAM(eps, T, rag, False, True), CAM(eps, T, rag, True, False)]
        for c in cands:
            kept = []
            if c.dyn: c.learn(Qtr); kept = c.sandbox(Qval)
            c.read = 0; res = evaluate(c, Q)
            nq = sum(v[2] for v in res.values()); acc = {k: v[0] / v[2] for k, v in res.items()}
            fm = sum(v[1] for v in res.values()) / nq; corr = sum(v[0] for v in res.values())
            rows.append(dict(seed=seed, system=c.name, bytes=c.bytes, retr_bytes_per_q=c.read / nq,
                             facts_per_byte_cost=corr / (c.bytes + c.read / nq), bytes_per_correct_fact=c.bytes / (acc["exact"] * n_facts),
                             **{f"acc_{k}": v for k, v in acc.items()}, false_memory=fm, sandbox_kept=kept))
        # same metric for grep & NEURON (retrieval cost = raw bytes scanned)
        for S in [Grep(T), Neuron(eps, T)]:
            res = evaluate(S, Q); nq = sum(v[2] for v in res.values()); corr = sum(v[0] for v in res.values())
            if isinstance(S, Grep): rq = len("\n".join(T))
            else:
                rq = np.mean([sum(len(T[i]) for i in S.C[S.edev[q["ent"]]].get(q["ent"], [])) if q["ent"] in S.edev else 0 for q in Q])
            rows.append(dict(seed=seed, system=S.name, bytes=S.bytes, retr_bytes_per_q=float(rq), facts_per_byte_cost=corr / (S.bytes + rq),
                             false_memory=sum(v[1] for v in res.values()) / nq))
        rq = rag.E.nbytes + 5 * np.mean([len(t) for t in T]); res = evaluate(rag, Q); corr = sum(v[0] for v in res.values())
        rows.append(dict(seed=seed, system=rag.name, bytes=rag.bytes, retr_bytes_per_q=float(rq), facts_per_byte_cost=corr / (rag.bytes + rq), false_memory=sum(v[1] for v in res.values()) / 1500))
        for m in mps_arm(eps): rows.append(dict(seed=seed, system=f"7_mps_chi{m['chi']}", **m))
        print(seed, "done", flush=True)
    (OUT / "amend1_rows.json").write_text(json.dumps(rows, indent=1))
    agg = {}
    for n in sorted({r["system"] for r in rows}):
        rs = [r for r in rows if r["system"] == n]
        agg[n] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if isinstance(rs[0][k], (int, float)) and k != "seed"}
    by = lambda n, s: next(r for r in rows if r["system"] == n and r["seed"] == s)
    wins = sum(by("6_cam", s)["facts_per_byte_cost"] >= by("5_neuron_hybrid", s)["facts_per_byte_cost"] for s in range(5))
    fm_ok = bool(agg["6_cam"]["false_memory"] <= agg["5_neuron_hybrid"]["false_memory"] + 0.01); wins = int(wins)
    verdict = dict(H2_seed_wins=wins, H2_fm_ok=fm_ok, H2="SUPPORTED" if wins >= 4 and fm_ok else "NOT SUPPORTED",
                   script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest())
    (OUT / "amend1_summary.json").write_text(json.dumps(dict(agg=agg, verdict=verdict), indent=1))
    print(json.dumps(verdict))
    for n, a in agg.items(): print(n, {k: round(v, 4) for k, v in a.items()})
if __name__ == "__main__": main()
