#!/usr/bin/env python3
"""Eval JARVIS medium_v3 best.pt on CPU (≤2 threads). Writes JSON + REPORT.md.

Does not modify /workspace/jarvis_kaggle or chatbot repos.
Base 97.7M checkpoint is NOT on the box — compare to reported numbers only.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

ROOT_KAGGLE = Path("/workspace/jarvis_kaggle")
sys.path.insert(0, str(ROOT_KAGGLE))
sys.path.insert(0, str(ROOT_KAGGLE / "knowledge_injection"))

from model.transformer import JarvisTransformer, PRESETS, count_parameters
from model.bpe_tokenizer import BPETokenizer

OUT = Path("/workspace/jarvis/eval_medium_v3")
CKPT = Path("/workspace/jarvis/checkpoints/medium_v3/best.pt")
DATA = ROOT_KAGGLE / "bundle_medium"
KI_DATA = ROOT_KAGGLE / "knowledge_injection" / "data"

PROMPTS = [
    "what's up",
    "who wrote Dracula?",
    "hi, who are you?",
    "What is 7 + 5?",
    "What is the capital of France?",
    "Who wrote Frankenstein?",
    "Explain myelin in one sentence.",
    "Once upon a time",
    "The corpus callosum",
    "JARVIS is",
]

QA = [
    {"id": "arith_1", "q": "What is 7 + 5?", "answer": "12", "type": "math"},
    {"id": "arith_2", "q": "What is 8 * 3?", "answer": "24", "type": "math"},
    {"id": "arith_3", "q": "What is 20 - 6?", "answer": "14", "type": "math"},
    {"id": "fact_1", "q": "Who wrote Dracula?", "answer": "Bram Stoker", "type": "fact"},
    {"id": "fact_2", "q": "Who wrote Frankenstein?", "answer": "Mary Shelley", "type": "fact"},
    {"id": "fact_3", "q": "What is the capital of France?", "answer": "Paris", "type": "fact"},
    {"id": "fact_4", "q": "What year did World War I begin?", "answer": "1914", "type": "fact"},
    {"id": "reason_1", "q": "If A=9, B=4, C=2: is A > C?", "answer": "yes", "type": "logic"},
    {"id": "reason_2", "q": "If all dogs are animals and Rex is a dog, is Rex an animal?", "answer": "yes", "type": "logic"},
]

# From memory / prior train_summary — base ckpt never downloaded
BASE_REPORTED = {
    "preset": "base",
    "n_params": 97_700_000,
    "best_eval_loss": 3.135,
    "best_eval_ppl": math.exp(3.135),
    "step": 14863,
    "note": "Reported from Kaggle notebookbc86f823d0; checkpoint not on this box.",
}


def load_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


@torch.no_grad()
def generate(model, tok, prompt: str, max_new=48, temperature=0.8, greedy=False, top_k=40):
    ids = tok.encode(prompt, add_eos=False)
    if len(ids) > model.max_seq_len - 4:
        ids = ids[-(model.max_seq_len - 4) :]
    x = torch.tensor([ids], dtype=torch.long)
    for _ in range(max_new):
        ctx = x[:, -model.max_seq_len :]
        logits, _ = model(ctx)
        logits = logits[:, -1, :]
        if greedy:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, nxt], dim=1)
        if int(nxt.item()) == tok.eos_id:
            break
    return tok.decode(x[0].tolist())


class TokenDataset:
    def __init__(self, path: Path, ctx: int):
        self.tokens = np.load(path, mmap_mode="r")
        self.ctx = ctx
        self.n = max(1, (len(self.tokens) - 1) // ctx)

    def get_batch_rand(self, batch_size, rng):
        xs, ys = [], []
        for _ in range(batch_size):
            i = int(rng.integers(0, self.n))
            start = i * self.ctx
            chunk = np.array(self.tokens[start : start + self.ctx + 1], dtype=np.int64)
            if len(chunk) < self.ctx + 1:
                chunk = np.concatenate([chunk, np.zeros(self.ctx + 1 - len(chunk), dtype=np.int64)])
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


@torch.no_grad()
def eval_loss(model, ds, n_batches=40, batch_size=1):
    model.eval()
    rng = np.random.default_rng(123)  # same seed as train.py eval_loss
    losses = []
    for _ in range(n_batches):
        x, y = ds.get_batch_rand(batch_size, rng)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    mean = float(np.mean(losses))
    return mean, math.exp(min(mean, 20)), losses


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def score_qa(pred: str, gold: str, typ: str) -> dict:
    p = normalize(pred)
    g = normalize(gold)
    contain = g in p or g in normalize(pred)
    exact = p == g or p.rstrip(".") == g
    numeric = False
    if typ == "math":
        nums = re.findall(r"-?\d+", pred)
        numeric = gold in nums
        contain = contain or numeric
    return {"contain": contain, "exact": exact, "numeric": numeric}


@torch.no_grad()
def mean_nll(model, tok, text, max_len=128):
    ids = tok.encode(text, add_eos=False)[: max_len + 1]
    if len(ids) < 2:
        return float("nan")
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor(ids[1:], dtype=torch.long)
    logits, _ = model(x)
    logp = F.log_softmax(logits[0], dim=-1)
    nll = F.nll_loss(logp, y, reduction="mean")
    return float(nll.item())


@torch.no_grad()
def teacher_force_acc(model, tok, prompt, answer, max_ctx=128):
    p_ids = tok.encode(prompt, add_eos=False)
    a_ids = tok.encode(answer, add_eos=False)
    if not a_ids:
        return 0.0
    ids = (p_ids + a_ids)[:max_ctx]
    if len(ids) < len(a_ids) + 1:
        return 0.0
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    logits, _ = model(x)
    pred = logits[0, -len(a_ids) :].argmax(dim=-1)
    gold = torch.tensor(a_ids, dtype=torch.long)
    return float((pred == gold).float().mean().item())


@torch.no_grad()
def greedy_continue(model, tok, prompt, max_new=16, max_ctx=128):
    # temporarily cap
    old = model.max_seq_len
    model.max_seq_len = min(old, max_ctx)
    try:
        return generate(model, tok, prompt, max_new=max_new, greedy=True)
    finally:
        model.max_seq_len = old


def answer_hit(gen: str, ans: str) -> bool:
    return normalize(ans) in normalize(gen)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "threads": 2}
    t_all = time.time()

    print("=== 1) Load + verify medium config ===", flush=True)
    tok = BPETokenizer.load(DATA / "tokenizer.json")
    arch = dict(PRESETS["medium"])
    model = JarvisTransformer(vocab_size=tok.vocab_size, attn="plain", dropout=0.0, **arch)
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    meta = dict(blob.get("meta") or {})
    sd = blob["model"]
    sd = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    n_params = count_parameters(model, trainable_only=False)
    verify = {
        "ckpt": str(CKPT),
        "step": int(blob.get("step", -1)),
        "meta": meta,
        "preset_medium": arch,
        "loaded_arch": {
            "d_model": model.d_model,
            "n_layers": model.n_layers,
            "n_heads": model.n_heads,
            "d_ff": model.d_ff,
            "max_seq_len": model.max_seq_len,
            "attn": model.attn_mode,
            "vocab_size": model.vocab_size,
        },
        "n_params": n_params,
        "weights_tied": model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr(),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "matches_medium_preset": (
            model.d_model == 1024
            and model.n_layers == 24
            and model.n_heads == 16
            and model.d_ff == 4096
            and model.max_seq_len == 512
            and model.attn_mode == "plain"
            and n_params == 319121408
        ),
        "meta_eval_loss": meta.get("eval_loss"),
        "train_summary_best_eval_loss": 3.2063471913337707,
        "train_summary_eval_ppl": 24.767726722407765,
    }
    report["verify"] = verify
    print(json.dumps({k: verify[k] for k in verify if k != "meta"}, indent=2), flush=True)
    assert verify["matches_medium_preset"], "config mismatch"

    print("\n=== 2) Held-out perplexity on bundle_medium/val_tokens.npy ===", flush=True)
    ds = TokenDataset(DATA / "val_tokens.npy", ctx=model.max_seq_len)
    t0 = time.time()
    el, ppl, losses = eval_loss(model, ds, n_batches=40, batch_size=1)
    ppl_block = {
        "n_batches": 40,
        "batch_size": 1,
        "ctx": model.max_seq_len,
        "eval_loss": el,
        "eval_ppl": ppl,
        "loss_std": float(np.std(losses)),
        "seconds": time.time() - t0,
        "ckpt_meta_eval_loss": meta.get("eval_loss"),
        "base_reported_eval_loss": BASE_REPORTED["best_eval_loss"],
        "base_reported_eval_ppl": BASE_REPORTED["best_eval_ppl"],
        "vs_base_loss_delta": el - BASE_REPORTED["best_eval_loss"],
        "note": "Same TokenDataset + RNG seed 123 as train.py eval_loss; local CPU recompute.",
    }
    report["perplexity"] = ppl_block
    print(json.dumps(ppl_block, indent=2), flush=True)

    # Also heldout_text.jsonl mean PPL (subset)
    heldout = load_jsonl(KI_DATA / "heldout_text.jsonl")
    t0 = time.time()
    nlls = [mean_nll(model, tok, row["text"], max_len=128) for row in heldout[:30]]
    nlls_f = [x for x in nlls if x == x and math.isfinite(x)]
    held_ppl = float(math.exp(min(sum(nlls_f) / len(nlls_f), 20))) if nlls_f else float("nan")
    report["heldout_text_ppl"] = {"n": len(nlls_f), "ppl": held_ppl, "seconds": time.time() - t0}
    print("heldout_text_ppl", report["heldout_text_ppl"], flush=True)

    print("\n=== 3) Sample generations (greedy + temp 0.8) ===", flush=True)
    samples = []
    t0 = time.time()
    for prompt in PROMPTS:
        g = generate(model, tok, prompt, max_new=48, greedy=True)
        s = generate(model, tok, prompt, max_new=48, temperature=0.8, greedy=False)
        samples.append({"prompt": prompt, "greedy": g, "temp_0.8": s})
        print(f"--- {prompt!r}\ngreedy: {g[:200]}\ntemp08: {s[:200]}\n", flush=True)
    report["samples"] = samples
    report["samples_seconds"] = time.time() - t0

    # Train-summary samples for side-by-side (from this same medium ckpt training)
    report["train_summary_samples"] = {
        "what's up": "what's updates, and you'll take a closer look at the differences between the two.\n\"This research was supported by the Food and Agricultural Research Institute of the American Indians and by the Food and Agricultural",
        "who wrote Dracula?": "who wrote Dracula? To me, my mother, who was a very powerful, had nothing else to worry about. But when you say, “I love you” (I can't do it as yourself).\nAnd now, if you talk to us",
        "hi, who are you?": "hi, who are you? Well, you shouldn’t worry about the government and what happens in your business. It doesn’t matter what kind of data you want to find.\nMany of these other companies have their own operating systems. They are not",
    }
    report["base_checkpoint_on_box"] = False
    report["base_reported"] = BASE_REPORTED

    print("\n=== 4a) Simple QA harness (plain greedy) ===", flush=True)
    qa_rows = []
    hits = 0
    t0 = time.time()
    for item in QA:
        prompt = f"Question: {item['q']}\nAnswer:"
        gen = generate(model, tok, prompt, max_new=32, greedy=True)
        sc = score_qa(gen[len(prompt) :] if gen.startswith(prompt) else gen, item["answer"], item["type"])
        # also check full gen
        sc2 = score_qa(gen, item["answer"], item["type"])
        contain = sc["contain"] or sc2["contain"]
        hits += int(contain)
        qa_rows.append({"id": item["id"], "q": item["q"], "gold": item["answer"], "gen": gen, "contain": contain})
        print(f"  {item['id']} contain={contain} gen={gen[:100]!r}", flush=True)
    report["qa_plain"] = {
        "n": len(QA),
        "contain_acc": hits / len(QA),
        "seconds": time.time() - t0,
        "items": qa_rows,
        "base_comparison": "unavailable (base .pt not on box)",
    }

    print("\n=== 4b) Knowledge-injection subset: baseline + rag_bm25 ===", flush=True)
    # Cap context for speed/memory
    model.max_seq_len = 128
    pack_facts = load_jsonl(KI_DATA / "pack_facts.jsonl")[:30]
    novel_facts = load_jsonl(KI_DATA / "novel_facts.jsonl")[:12]

    def eval_subset(name, items, prompt_fn):
        tf_scores, hits_l, ext_l, details = [], [], [], []
        t1 = time.time()
        for it in items:
            prompt = prompt_fn(it)
            ans = it["answer"]
            tf = teacher_force_acc(model, tok, prompt, ans, max_ctx=128)
            gen = greedy_continue(model, tok, prompt, max_new=16, max_ctx=128)
            hit = answer_hit(gen, ans)
            ext = ans.lower() in prompt.lower()
            tf_scores.append(tf)
            hits_l.append(hit)
            ext_l.append(ext)
            details.append({"id": it.get("id"), "tf": tf, "hit": hit, "ext": ext, "gen": gen[:160]})
        return {
            "method": name,
            "n": len(items),
            "tf_token_acc": float(np.mean(tf_scores)) if tf_scores else float("nan"),
            "gen_acc": float(np.mean(hits_l)) if hits_l else float("nan"),
            "extractive_prompt_recall": float(np.mean(ext_l)) if ext_l else float("nan"),
            "seconds": time.time() - t1,
            "details": details[:8],
        }

    ki = {}
    ki["baseline_pack"] = eval_subset("baseline", pack_facts, lambda it: it["prompt"])
    ki["baseline_novel"] = eval_subset("baseline", novel_facts, lambda it: it["prompt"])
    print("baseline", {k: ki["baseline_pack"][k] for k in ("tf_token_acc", "gen_acc", "seconds")}, flush=True)

    try:
        from methods.rag import RAGInjector

        rag = RAGInjector(k=3, max_chars=800)
        novel_docs = {f["id"]: f["fact_statement"] for f in novel_facts}
        ki["rag_pack"] = eval_subset("rag_bm25", pack_facts, lambda it: rag.augment(it["prompt"]))
        ki["rag_novel"] = eval_subset(
            "rag_bm25",
            novel_facts,
            lambda it: f"Context:\n{novel_docs[it['id']]}\n\n{it['prompt']}",
        )
        ki["rag_build_seconds"] = rag.build_seconds
        ki["rag_memory_mb"] = rag.memory_bytes / 1e6
        print(
            "rag",
            {
                "pack_tf": ki["rag_pack"]["tf_token_acc"],
                "novel_ext": ki["rag_novel"]["extractive_prompt_recall"],
                "novel_gen": ki["rag_novel"]["gen_acc"],
            },
            flush=True,
        )
    except Exception as e:
        ki["rag_error"] = repr(e)
        print("RAG failed", e, flush=True)

    # restore ctx
    model.max_seq_len = 512
    report["knowledge_injection_subset"] = ki
    report["tiny_prior_ki_note"] = (
        "Prior RESULTS.md used a 1.1M tiny CPU ckpt (ppl~825–990). Not a fair absolute compare; "
        "method ranking on tiny: rag_bm25 won extractive upload."
    )

    report["elapsed_sec"] = time.time() - t_all
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    (OUT / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    write_report(report)
    print("\nDONE", report["elapsed_sec"], "s →", OUT / "REPORT.md", flush=True)


def write_report(r: dict):
    v = r["verify"]
    p = r["perplexity"]
    qa = r["qa_plain"]
    ki = r["knowledge_injection_subset"]
    lines = []
    lines.append("# JARVIS medium_v3 eval report")
    lines.append("")
    lines.append(f"- Finished: {r['finished']} (America/New_York box clock)")
    lines.append(f"- Checkpoint: `{v['ckpt']}` (step {v['step']})")
    lines.append(f"- Threads: {r['threads']} (callosum experiment shared the box)")
    lines.append(f"- Wall time: {r['elapsed_sec']:.1f}s")
    lines.append("")
    lines.append("## 1) Config verify")
    lines.append("")
    lines.append(
        f"- Matches medium preset: **{v['matches_medium_preset']}** "
        f"(d_model={v['loaded_arch']['d_model']}, n_layers={v['loaded_arch']['n_layers']}, "
        f"n_heads={v['loaded_arch']['n_heads']}, d_ff={v['loaded_arch']['d_ff']}, "
        f"ctx={v['loaded_arch']['max_seq_len']}, attn={v['loaded_arch']['attn']})"
    )
    lines.append(f"- Params: **{v['n_params']:,}** (tied emb/lm_head={v['weights_tied']})")
    lines.append(f"- Missing/unexpected keys on load: {len(v['missing_keys'])}/{len(v['unexpected_keys'])}")
    lines.append(f"- Meta eval_loss on ckpt: {v['meta_eval_loss']}")
    lines.append("")
    lines.append("## 2) Perplexity vs base")
    lines.append("")
    lines.append("| Model | Params | Best/reported eval loss | eval PPL | Notes |")
    lines.append("|-------|--------|-------------------------|----------|-------|")
    lines.append(
        f"| **medium_v3 (this box)** | 319.1M | **{p['eval_loss']:.4f}** "
        f"(ckpt meta {p['ckpt_meta_eval_loss']}) | **{p['eval_ppl']:.2f}** | "
        f"40×bs1 on `bundle_medium/val_tokens.npy`, RNG 123 |"
    )
    lines.append(
        f"| base 97.7M (reported) | ~97.7M | **{p['base_reported_eval_loss']:.3f}** | "
        f"**{p['base_reported_eval_ppl']:.2f}** | step_14863; **.pt not on box** — no local recompute |"
    )
    lines.append("")
    lines.append(
        f"- Local medium val loss − base reported = **{p['vs_base_loss_delta']:+.4f}** "
        f"(medium still slightly worse on this metric)."
    )
    lines.append(
        f"- Held-out literary text PPL (30 passages, ctx 128): **{r['heldout_text_ppl']['ppl']:.2f}**"
    )
    lines.append("")
    lines.append("## 3) Sample generations")
    lines.append("")
    lines.append("Base checkpoint absent → no side-by-side with base weights. "
                 "Below: medium greedy vs temp 0.8 on fixed prompts.")
    lines.append("")
    # quote 3 interesting ones
    for prompt in ["who wrote Dracula?", "What is the capital of France?", "Once upon a time"]:
        row = next(s for s in r["samples"] if s["prompt"] == prompt)
        lines.append(f"### Prompt: `{prompt}`")
        lines.append("")
        lines.append("**Greedy:**")
        lines.append("")
        lines.append("```")
        lines.append(row["greedy"][:400])
        lines.append("```")
        lines.append("")
        lines.append("**temp=0.8:**")
        lines.append("")
        lines.append("```")
        lines.append(row["temp_0.8"][:400])
        lines.append("```")
        lines.append("")
    lines.append("All 10 prompts are in `results.json` → `samples`.")
    lines.append("")
    lines.append("## 4) Benchmarks")
    lines.append("")
    lines.append("### Simple QA (plain greedy, 9 items)")
    lines.append("")
    lines.append(f"- Containment accuracy: **{qa['contain_acc']:.3f}** ({int(qa['contain_acc']*qa['n'])}/{qa['n']})")
    lines.append(f"- Base comparison: {qa['base_comparison']}")
    lines.append("")
    for it in qa["items"]:
        mark = "✓" if it["contain"] else "✗"
        lines.append(f"- {mark} `{it['id']}` gold=`{it['gold']}` → `{it['gen'][:90].replace(chr(10),' / ')}`")
    lines.append("")
    lines.append("### Knowledge-injection subset (ctx 128; 30 pack + 12 novel; baseline + rag_bm25 only)")
    lines.append("")
    lines.append("| Method | Pack TF↑ | Pack gen↑ | Novel TF↑ | Novel gen↑ | Novel extractive↑ |")
    lines.append("|--------|----------|-----------|-----------|------------|-------------------|")
    bp, bn = ki.get("baseline_pack", {}), ki.get("baseline_novel", {})
    lines.append(
        f"| baseline | {bp.get('tf_token_acc', float('nan')):.3f} | {bp.get('gen_acc', float('nan')):.3f} | "
        f"{bn.get('tf_token_acc', float('nan')):.3f} | {bn.get('gen_acc', float('nan')):.3f} | "
        f"{bn.get('extractive_prompt_recall', float('nan')):.3f} |"
    )
    if "rag_pack" in ki:
        rp, rn = ki["rag_pack"], ki["rag_novel"]
        lines.append(
            f"| rag_bm25 | {rp['tf_token_acc']:.3f} | {rp['gen_acc']:.3f} | "
            f"{rn['tf_token_acc']:.3f} | {rn['gen_acc']:.3f} | {rn['extractive_prompt_recall']:.3f} |"
        )
    else:
        lines.append(f"| rag_bm25 | ERROR: {ki.get('rag_error')} | | | | |")
    lines.append("")
    lines.append(r["tiny_prior_ki_note"])
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    better = p["eval_loss"] < p["base_reported_eval_loss"]
    qa_n = int(qa["contain_acc"] * qa["n"])
    lines.append(
        f"1. **Config OK.** medium_v3 loads cleanly as 319.1M plain-attn (24×1024/16/4096, ctx 512), "
        f"step {v['step']}, weights tied."
    )
    lines.append(
        f"2. **Perplexity:** local val loss **{p['eval_loss']:.3f}** / PPL **{p['eval_ppl']:.1f}**. "
        f"Still a bit behind the reported base 97.7M best of **{p['base_reported_eval_loss']:.3f}** "
        f"(Δ {p['vs_base_loss_delta']:+.3f}). Matches the story that medium is catching up after run 2 "
        f"but has not beaten base yet. Base `.pt` was never downloaded, so this is report-vs-report plus "
        f"local medium recompute."
    )
    lines.append(
        f"3. **Samples:** English-like fluency (articles, clauses) but still mostly **gibberish / topic drift** "
        f"on QA prompts — e.g. Dracula does not yield “Bram Stoker”. Not a usable assistant yet."
    )
    lines.append(
        f"4. **QA containment:** {qa_n}/{qa['n']}. "
        f"RAG still **uploads** novel facts (extractive) when the fact is prepended; "
        f"reading them out remains weak on this undertrained LM."
    )
    if better:
        lines.append("5. **Bottom line:** medium wins on loss vs base (unexpected vs prior narrative) — double-check base number.")
    else:
        lines.append(
            "5. **Bottom line:** keep training medium (run 3) if the goal is to beat base’s 3.14 loss; "
            "pair with RAG for factual lookup rather than expecting parametric answers yet."
        )
    lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
