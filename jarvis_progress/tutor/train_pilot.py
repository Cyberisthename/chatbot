"""Pilot trainer: tutor | no_expl | shuffled | star arms, matched TOKEN_BUDGET."""
from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

torch.set_num_threads(1)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/workspace/jarvis_kaggle")

from model.transformer import JarvisTransformer, count_parameters  # noqa: E402

from batching import collate, tokens_to_xy
from curriculum import CURRICULUM_SLICES, build_datasets, save_meta
from teacher import Example, extract_answer_from_generation, grade_exact
from vocab import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, decode, encode

# ---- frozen pilot hyperparams ----
# Tiny CPU pilot (box is shared with other jobs). Tokens matched across arms; wall-clock is not.
PILOT_ARCH = dict(d_model=64, n_layers=3, n_heads=4, d_ff=256, max_seq_len=64)
TOKEN_BUDGET = 60_000
BATCH_SIZE = 8
LR = 3e-4
PROBE_EVERY = 40  # optimizer steps
MASTERY = 0.75
STAR_ATTEMPTS = 2
STAR_TEMP = 0.8
STAR_SAMPLE_FRAC = 0.35  # only this fraction of batch items attempt self-sample each step
MAX_NEW = 32
SEEDS = [0, 1, 2, 3, 4]
ARMS = ["tutor", "no_expl", "shuffled", "star"]
RESULTS_DIR = ROOT / "results"
MAX_STEPS_CAP = 20_000  # safety vs zero-token loops


def make_model(seed: int) -> JarvisTransformer:
    torch.manual_seed(seed)
    model = JarvisTransformer(vocab_size=VOCAB_SIZE, attn="plain", dropout=0.1, **PILOT_ARCH)
    return model


@torch.no_grad()
def generate_tokens(model, prompt_toks: Sequence[str], max_new: int, temperature: float, device) -> List[str]:
    model.eval()
    ids = encode(list(prompt_toks))
    # ensure fits
    max_ctx = model.max_seq_len
    if len(ids) >= max_ctx:
        ids = ids[-(max_ctx - 1) :]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    greedy = temperature <= 0
    for _ in range(max_new):
        ctx = x[:, -model.max_seq_len :]
        logits, _ = model(ctx)
        logits = logits[:, -1, :]
        if greedy:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / max(temperature, 1e-6)
            v, _ = torch.topk(logits, min(40, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, nxt], dim=1)
        if int(nxt.item()) == EOS_ID:
            break
    return decode(x[0].tolist())


def eval_exact(model, examples: Sequence[Example], device, max_items: Optional[int] = None) -> Dict:
    model.eval()
    items = list(examples)
    if max_items is not None:
        items = items[:max_items]
    correct = 0
    by_task = defaultdict(lambda: [0, 0])
    for ex in items:
        gen = generate_tokens(model, ex.prompt_tokens, MAX_NEW, temperature=0.0, device=device)
        pred = extract_answer_from_generation(gen)
        ok = grade_exact(pred, ex.answer_tokens)
        correct += int(ok)
        by_task[ex.task][0] += int(ok)
        by_task[ex.task][1] += 1
    acc = correct / max(1, len(items))
    return {
        "acc": acc,
        "n": len(items),
        "by_task": {k: {"correct": v[0], "n": v[1], "acc": v[0] / max(1, v[1])} for k, v in by_task.items()},
    }


def example_train_tokens(ex: Example, arm: str) -> List[str]:
    if arm == "no_expl":
        return ex.noexpl_tokens
    return ex.full_tokens


class CurriculumPointer:
    def __init__(self, slice_indices: List[List[int]], pool: List[Example]):
        self.slice_indices = slice_indices
        self.pool = pool
        self.slice_i = 0
        self.retry_q: List[int] = []

    def current_indices(self) -> List[int]:
        base = list(self.slice_indices[min(self.slice_i, len(self.slice_indices) - 1)])
        return self.retry_q + base

    def advance_if(self, probe_acc: float) -> bool:
        if probe_acc >= MASTERY and self.slice_i < len(self.slice_indices) - 1:
            self.slice_i += 1
            self.retry_q = []
            return True
        return False

    def add_retries(self, idxs: List[int]):
        # keep unique, cap
        seen = set(self.retry_q)
        for i in idxs:
            if i not in seen:
                self.retry_q.append(i)
                seen.add(i)
        self.retry_q = self.retry_q[-64:]


def train_arm(arm: str, seed: int, ds: Dict, device: torch.device) -> Dict:
    t0 = time.time()
    model = make_model(seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(seed + 17)
    pool: List[Example] = ds["train_pool"]
    slice_indices = ds["slice_indices"]
    cur = CurriculumPointer(slice_indices, pool)

    # shuffled uses all indices
    all_idx = list(range(len(pool)))

    # star error weights
    star_fail_w = defaultdict(lambda: 1.0)

    tokens_used = 0
    steps = 0
    losses: List[float] = []
    probe_log = []
    n_star_kept = 0
    n_star_fallback = 0
    n_star_attempts = 0

    model.train()
    while tokens_used < TOKEN_BUDGET and steps < MAX_STEPS_CAP:
        batch_ex: List[Example] = []
        batch_tok_lists: List[List[str]] = []

        if arm in ("tutor", "no_expl"):
            idxs = cur.current_indices()
            pick = [idxs[rng.randrange(len(idxs))] for _ in range(BATCH_SIZE)]
            for i in pick:
                ex = pool[i]
                batch_ex.append(ex)
                batch_tok_lists.append(example_train_tokens(ex, arm))
        elif arm == "shuffled":
            pick = [all_idx[rng.randrange(len(all_idx))] for _ in range(BATCH_SIZE)]
            for i in pick:
                ex = pool[i]
                batch_ex.append(ex)
                batch_tok_lists.append(ex.full_tokens)
        elif arm == "star":
            # prefer high-fail-weight items from current slice prompts
            idxs = cur.current_indices()
            weights = [star_fail_w[i] for i in idxs]
            pick = rng.choices(idxs, weights=weights, k=BATCH_SIZE)
            for i in pick:
                ex = pool[i]
                kept = None
                do_sample = rng.random() < STAR_SAMPLE_FRAC
                if do_sample:
                    for _attempt in range(STAR_ATTEMPTS):
                        n_star_attempts += 1
                        star_prompt = ["<bos>", ex.task, "IN:"] + list(
                            ex.full_tokens[ex.full_tokens.index("IN:") + 1 : ex.full_tokens.index("<sep>")]
                        ) + ["<sep>", "EXPLAIN:"]
                        gen = generate_tokens(model, star_prompt, MAX_NEW, STAR_TEMP, device)
                        pred_ans = extract_answer_from_generation(gen)
                        if grade_exact(pred_ans, ex.answer_tokens) and "ANSWER:" in gen:
                            kept = gen if gen[-1] == "<eos>" else gen + ["<eos>"]
                            if kept[0] != "<bos>":
                                kept = ["<bos>"] + kept
                            n_star_kept += 1
                            star_fail_w[i] = max(1.0, star_fail_w[i] * 0.5)
                            break
                    if kept is None:
                        n_star_fallback += 1
                        star_fail_w[i] = min(16.0, star_fail_w[i] * 1.5)
                if kept is None:
                    kept = ex.full_tokens
                batch_ex.append(ex)
                batch_tok_lists.append(kept)
        else:
            raise ValueError(arm)

        # collate
        triples = [tokens_to_xy(toks, PILOT_ARCH["max_seq_len"]) for toks in batch_tok_lists]
        xbat, ybat, n_tok = collate(triples, PILOT_ARCH["max_seq_len"])
        xbat = xbat.to(device)
        ybat = ybat.to(device)
        model.train()
        logits, loss = model(xbat, ybat)
        if loss is None or not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        steps += 1
        tokens_used += n_tok
        losses.append(float(loss.item()))

        if steps % PROBE_EVERY == 0:
            # mastery probe on current slice (tutor/no_expl) or ID probe snippet
            if arm in ("tutor", "no_expl"):
                idxs = cur.slice_indices[cur.slice_i]
                probe_ex = [pool[i] for i in idxs[:32]]
                # also track failures for retries
                model.eval()
                fail_idxs = []
                ok_n = 0
                for j, ex in enumerate(probe_ex):
                    gen = generate_tokens(model, ex.prompt_tokens, MAX_NEW, 0.0, device)
                    pred = extract_answer_from_generation(gen)
                    if grade_exact(pred, ex.answer_tokens):
                        ok_n += 1
                    else:
                        fail_idxs.append(idxs[j] if j < len(idxs) else idxs[0])
                pacc = ok_n / max(1, len(probe_ex))
                advanced = cur.advance_if(pacc)
                if not advanced:
                    cur.add_retries(fail_idxs)
                probe_log.append({"step": steps, "tokens": tokens_used, "slice": cur.slice_i, "probe_acc": pacc, "advanced": advanced})
            else:
                # light ID check
                sub = ds["id_probe"][:32]
                ev = eval_exact(model, sub, device)
                probe_log.append({"step": steps, "tokens": tokens_used, "slice": None, "probe_acc": ev["acc"], "advanced": False})
                if arm == "star":
                    # still nudge slice pointer slowly for prompt diversity (not mastery)
                    if cur.slice_i < len(slice_indices) - 1 and steps % (PROBE_EVERY * 4) == 0:
                        cur.slice_i += 1

        if steps % 200 == 0:
            print(f"  [{arm} seed={seed}] step={steps} tokens={tokens_used}/{TOKEN_BUDGET} loss={losses[-1]:.3f} slice={cur.slice_i}", flush=True)

    # final evals
    id_ev = eval_exact(model, ds["id_probe"], device, max_items=48)
    hold_len = eval_exact(model, ds["held_out_lengths"], device, max_items=48)
    hold_task = eval_exact(model, ds["held_out_tasks"], device, max_items=80)
    # macro over held-out tasks
    macro = []
    for t in ("COUNT", "ADD"):
        info = hold_task["by_task"].get(t)
        if info:
            macro.append(info["acc"])
    primary = sum(macro) / max(1, len(macro))

    ckpt_path = RESULTS_DIR / f"ckpt_{arm}_seed{seed}.pt"
    torch.save({"model": model.state_dict(), "arch": PILOT_ARCH, "vocab_size": VOCAB_SIZE, "arm": arm, "seed": seed}, ckpt_path)

    out = {
        "arm": arm,
        "seed": seed,
        "n_params": count_parameters(model, trainable_only=False),
        "steps": steps,
        "tokens_used": tokens_used,
        "token_budget": TOKEN_BUDGET,
        "final_slice": cur.slice_i if arm in ("tutor", "no_expl", "star") else None,
        "loss_last100_mean": sum(losses[-100:]) / max(1, len(losses[-100:])),
        "id_probe": id_ev,
        "held_out_lengths": hold_len,
        "held_out_tasks": hold_task,
        "primary_held_out_tasks_macro": primary,
        "star_stats": {
            "n_attempts": n_star_attempts,
            "n_kept": n_star_kept,
            "n_fallback": n_star_fallback,
            "keep_rate": n_star_kept / max(1, n_star_attempts),
        } if arm == "star" else None,
        "probe_log_tail": probe_log[-10:],
        "elapsed_sec": time.time() - t0,
        "ckpt": str(ckpt_path),
    }
    return out


def maybe_student_teacher(ds: Dict, device: torch.device, teacher_ckpt: Path, filter_on: bool, seed: int = 99) -> Dict:
    """Optional: teacher generates practice for a fresh student; checker filter vs not."""
    blob = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    teacher = make_model(0).to(device)
    teacher.load_state_dict(blob["model"])
    teacher.eval()

    student = make_model(seed).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(seed)
    pool = ds["train_pool"]
    tokens_used = 0
    steps = 0
    n_kept = 0
    n_total = 0

    while tokens_used < TOKEN_BUDGET and steps < MAX_STEPS_CAP:
        batch_toks = []
        for _ in range(BATCH_SIZE):
            ex = pool[rng.randrange(len(pool))]
            star_prompt = ["<bos>", ex.task, "IN:"] + list(
                ex.full_tokens[ex.full_tokens.index("IN:") + 1 : ex.full_tokens.index("<sep>")]
            ) + ["<sep>", "EXPLAIN:"]
            gen = generate_tokens(teacher, star_prompt, MAX_NEW, STAR_TEMP, device)
            n_total += 1
            pred = extract_answer_from_generation(gen)
            ok = grade_exact(pred, ex.answer_tokens)
            if filter_on and not ok:
                # skip; use gold instead to keep budget moving with clean data
                batch_toks.append(ex.full_tokens)
            elif (not filter_on) or ok:
                kept = gen if gen[-1] == "<eos>" else gen + ["<eos>"]
                if kept[0] != "<bos>":
                    kept = ["<bos>"] + kept
                batch_toks.append(kept)
                if ok:
                    n_kept += 1
            else:
                batch_toks.append(ex.full_tokens)
        triples = [tokens_to_xy(toks, PILOT_ARCH["max_seq_len"]) for toks in batch_toks]
        xbat, ybat, n_tok = collate(triples, PILOT_ARCH["max_seq_len"])
        student.train()
        _, loss = student(xbat.to(device), ybat.to(device))
        if loss is None:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
        tokens_used += n_tok

    hold_task = eval_exact(student, ds["held_out_tasks"], device)
    return {
        "filter_on": filter_on,
        "seed": seed,
        "teacher_ckpt": str(teacher_ckpt),
        "tokens_used": tokens_used,
        "steps": steps,
        "n_teacher_gens": n_total,
        "n_kept_correct": n_kept,
        "held_out_tasks": hold_task,
        "primary": hold_task["acc"],
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    print(f"Building datasets… vocab={VOCAB_SIZE}", flush=True)
    ds = build_datasets(n_train_per=30, n_eval_per=16)
    save_meta(RESULTS_DIR / "data_meta.json", ds)
    # param count
    m0 = make_model(0)
    n_params = count_parameters(m0, trainable_only=False)
    print(f"Pilot model params={n_params} arch={PILOT_ARCH} budget={TOKEN_BUDGET} arms={ARMS} seeds={SEEDS}", flush=True)
    (RESULTS_DIR / "run_config.json").write_text(json.dumps({
        "arch": PILOT_ARCH,
        "n_params": n_params,
        "vocab_size": VOCAB_SIZE,
        "token_budget": TOKEN_BUDGET,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "seeds": SEEDS,
        "arms": ARMS,
        "mastery": MASTERY,
        "star_attempts": STAR_ATTEMPTS,
    }, indent=2))

    all_rows = []
    for seed in SEEDS:
        for arm in ARMS:
            print(f"\n=== TRAIN arm={arm} seed={seed} ===", flush=True)
            row = train_arm(arm, seed, ds, device)
            out_path = RESULTS_DIR / f"run_{arm}_seed{seed}.json"
            out_path.write_text(json.dumps(row, indent=2))
            print(f"  primary={row['primary_held_out_tasks_macro']:.3f} id={row['id_probe']['acc']:.3f} "
                  f"held_len={row['held_out_lengths']['acc']:.3f} time={row['elapsed_sec']:.1f}s", flush=True)
            all_rows.append(row)

    (RESULTS_DIR / "all_runs.json").write_text(json.dumps(all_rows, indent=2))

    # Optional student-as-teacher (opt-in: RUN_STUDENT_TEACHER=1) — expensive on CPU
    tutor_ckpts = sorted(RESULTS_DIR.glob("ckpt_tutor_seed*.pt"))
    st_rows = []
    if tutor_ckpts and os.environ.get("RUN_STUDENT_TEACHER") == "1":
        best = None
        best_p = -1
        for r in all_rows:
            if r["arm"] == "tutor" and r["primary_held_out_tasks_macro"] > best_p:
                best_p = r["primary_held_out_tasks_macro"]
                best = r["ckpt"]
        if best:
            print("\n=== student_teacher filtered ===", flush=True)
            st_rows.append(maybe_student_teacher(ds, device, Path(best), filter_on=True, seed=99))
            print("\n=== student_teacher unfiltered ===", flush=True)
            st_rows.append(maybe_student_teacher(ds, device, Path(best), filter_on=False, seed=99))
            (RESULTS_DIR / "student_teacher.json").write_text(json.dumps(st_rows, indent=2))

    print("DONE training. Run analyze_pilot.py next.", flush=True)


if __name__ == "__main__":
    main()
