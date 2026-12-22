#!/usr/bin/env python3
"""Train JARVIS (base~100M / medium~320M) on Kaggle GPU or local CPU smoke.

Features:
  --attn plain|quantum
  mixed precision (AMP) on CUDA
  checkpoint every N minutes to --ckpt-dir (default /kaggle/working)
  resume from latest checkpoint
  rolling --keep-ckpts step_*.pt + best.pt (fp16 model-only), atomic + disk-aware saves
  early stopping (--patience evals on val loss)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.transformer import JarvisTransformer, PRESETS, count_parameters
from model.bpe_tokenizer import BPETokenizer


def find_data_dir(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        Path("/kaggle/input/jarvis-data"),
        Path("/kaggle/input/jarvisdata"),
        ROOT / "bundle",
        ROOT / "data",
    ]
    for c in candidates:
        if (c / "train_tokens.npy").exists() or (c / "meta.json").exists():
            return c
        # unzipped with nested folder
        if c.exists():
            for sub in c.iterdir():
                if sub.is_dir() and (sub / "train_tokens.npy").exists():
                    return sub
    for h in Path("/kaggle/input").rglob("train_tokens.npy"):
        return h.parent
    raise FileNotFoundError(f"No data dir found among {[str(x) for x in candidates]}")


class TokenDataset:
    def __init__(self, path: Path, ctx: int):
        self.tokens = np.load(path, mmap_mode="r")
        self.ctx = ctx
        self.n = max(1, (len(self.tokens) - 1) // ctx)

    def __len__(self):
        return self.n

    def get_batch(self, idx: int, device: torch.device):
        start = (idx % self.n) * self.ctx
        chunk = np.array(self.tokens[start : start + self.ctx + 1], dtype=np.int64)
        if len(chunk) < self.ctx + 1:
            pad = np.zeros(self.ctx + 1 - len(chunk), dtype=np.int64)
            chunk = np.concatenate([chunk, pad])
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        return x, y

    def get_batch_rand(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        xs, ys = [], []
        for _ in range(batch_size):
            i = int(rng.integers(0, self.n))
            start = i * self.ctx
            chunk = np.array(self.tokens[start : start + self.ctx + 1], dtype=np.int64)
            if len(chunk) < self.ctx + 1:
                chunk = np.concatenate(
                    [chunk, np.zeros(self.ctx + 1 - len(chunk), dtype=np.int64)]
                )
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        return x, y


def _step_of(p: Path) -> int:
    try:
        return int(p.stem.split("_", 1)[1])
    except Exception:
        return -1


def list_step_ckpts(ckpt_dir: Path):
    """step_*.pt sorted numerically, oldest first."""
    return sorted((p for p in ckpt_dir.glob("step_*.pt") if _step_of(p) >= 0), key=_step_of)


def _payload_bytes_estimate(model, opt, model_only: bool, fp16: bool) -> int:
    n = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    if fp16:
        n = n // 2
    if not model_only:
        for st in opt.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    n += v.numel() * v.element_size()
    return int(n * 1.05) + (1 << 20)


def _free_bytes(d: Path) -> int:
    import shutil
    return shutil.disk_usage(str(d)).free


def save_ckpt(path: Path, model, opt, scaler, step, meta: dict, *, keep: int = 2,
              model_only: bool = False, fp16: bool = False, rotate: bool = True) -> bool:
    """Atomic, disk-aware checkpoint save. Never raises; returns True on success."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        need = 2 * _payload_bytes_estimate(model, opt, model_only, fp16)
        free = _free_bytes(path.parent)
        if free < need:
            for old in list_step_ckpts(path.parent):
                if old == path:
                    continue
                print(f"  [ckpt] low disk ({free/1e9:.2f} GB < {need/1e9:.2f} GB): deleting {old.name}", flush=True)
                old.unlink(missing_ok=True)
                free = _free_bytes(path.parent)
                if free >= need:
                    break
        if free < need:
            print(f"  [ckpt] WARNING: skipping save of {path.name}; free {free/1e9:.2f} GB < needed {need/1e9:.2f} GB", flush=True)
            return False
        sd = model.state_dict()
        if fp16:
            sd = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
        payload = {"model": sd, "step": step, "meta": dict(meta, model_only=model_only, fp16=fp16)}
        if not model_only:
            payload["optimizer"] = opt.state_dict()
            payload["scaler"] = scaler.state_dict() if scaler is not None else None
        torch.save(payload, tmp)
        os.replace(tmp, path)
        if rotate:
            # tiny pointer file for resume (no second full copy like the old latest.pt fallback)
            ptr_tmp = path.parent / "latest.txt.tmp"
            ptr_tmp.write_text(path.name)
            os.replace(ptr_tmp, path.parent / "latest.txt")
            stale = path.parent / "latest.pt"
            if stale.is_symlink() or stale.exists():
                stale.unlink()
            olds = [p for p in list_step_ckpts(path.parent) if p != path]
            for old in olds[: max(0, len(olds) - (keep - 1))]:
                old.unlink(missing_ok=True)
                print(f"  [ckpt] rotated out {old.name}", flush=True)
        return True
    except Exception as e:
        print(f"  [ckpt] WARNING: save of {path.name} failed ({type(e).__name__}: {e}); training continues", flush=True)
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return False


def load_ckpt(path: Path, model, opt, scaler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = {k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float16 else v) for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    if opt is not None and ckpt.get("optimizer"):
        opt.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt.get("step", 0)), ckpt.get("meta", {})


@torch.no_grad()
def eval_loss(model, ds: TokenDataset, device, n_batches=20, batch_size=4, use_amp=False):
    model.eval()
    rng = np.random.default_rng(123)
    losses = []
    for _ in range(n_batches):
        x, y = ds.get_batch_rand(batch_size, rng, device)
        with autocast(device_type=device.type if hasattr(device, "type") else ("cuda" if use_amp else "cpu"), enabled=use_amp):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    mean = float(np.mean(losses))
    return mean, math.exp(min(mean, 20))


@torch.no_grad()
def sample_reply(model, tok: BPETokenizer, prompt: str, device, max_new=48, temperature=0.8):
    model.eval()
    ids = tok.encode(prompt, add_eos=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new=max_new, temperature=temperature, top_k=40, eos_id=tok.eos_id)
    return tok.decode(out[0].tolist())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--preset", choices=list(PRESETS), default="base")
    ap.add_argument("--attn", choices=("plain", "quantum"), default="plain")
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=None, help="max optimizer steps (None = time budget)")
    ap.add_argument("--hours", type=float, default=8.0, help="wall-clock train budget hours")
    ap.add_argument("--ckpt-dir", type=str, default="/kaggle/working")
    ap.add_argument("--ckpt-minutes", type=float, default=15.0)
    ap.add_argument("--keep-ckpts", type=int, default=2, help="rolling step_*.pt to keep")
    ap.add_argument("--best-full", action="store_true",
                    help="save best.pt with optimizer + fp32 (default: model-only fp16)")
    ap.add_argument("--patience", type=int, default=6, help="early stop after N evals w/o val improvement (0=off)")
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="activation checkpointing (needed for medium on 16GB)")
    ap.add_argument("--smoke", action="store_true", help="tiny preset + few steps")
    args = ap.parse_args(argv)

    if args.smoke:
        args.preset = "tiny"
        args.steps = args.steps or 5
        args.hours = 0.05
        args.batch_size = 2
        args.grad_accum = 1
        args.ckpt_minutes = 999
        args.log_every = 1
        args.eval_every = 5

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = (device.type == "cuda") and (not args.no_amp)
    print(f"device={device} amp={use_amp} attn={args.attn} preset={args.preset}", flush=True)

    data_dir = find_data_dir(args.data)
    meta = json.loads((data_dir / "meta.json").read_text()) if (data_dir / "meta.json").exists() else {}
    print(f"data_dir={data_dir}", flush=True)
    print(f"meta={meta}", flush=True)

    tok = BPETokenizer.load(data_dir / "tokenizer.json")
    vocab = tok.vocab_size
    arch = dict(PRESETS[args.preset])
    if args.d_model:
        arch["d_model"] = args.d_model
    if args.n_layers:
        arch["n_layers"] = args.n_layers
    if args.n_heads:
        arch["n_heads"] = args.n_heads
    if args.d_ff:
        arch["d_ff"] = args.d_ff
    if args.ctx:
        arch["max_seq_len"] = args.ctx
    elif not args.smoke and meta.get("ctx"):
        arch["max_seq_len"] = int(meta["ctx"])

    ctx = arch["max_seq_len"]
    train_ds = TokenDataset(data_dir / "train_tokens.npy", ctx)
    val_ds = TokenDataset(data_dir / "val_tokens.npy", ctx)

    use_ckpt = bool(args.grad_checkpoint) or (args.preset == "medium" and not args.smoke)
    model = JarvisTransformer(
        vocab_size=vocab, attn=args.attn, dropout=0.0,
        gradient_checkpointing=use_ckpt, **arch,
    ).to(device)
    n_params = count_parameters(model)
    print(f"n_params={n_params:,} arch={arch} grad_checkpoint={use_ckpt}", flush=True)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    try:
        scaler = GradScaler("cuda", enabled=use_amp)
    except TypeError:
        scaler = GradScaler(enabled=use_amp)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    resume = args.resume and not args.no_resume
    resume_from = None
    if resume:
        ptr = ckpt_dir / "latest.txt"
        if ptr.exists() and (ckpt_dir / ptr.read_text().strip()).exists():
            resume_from = ckpt_dir / ptr.read_text().strip()
        elif list_step_ckpts(ckpt_dir):
            resume_from = list_step_ckpts(ckpt_dir)[-1]
        elif (ckpt_dir / "latest.pt").exists():
            resume_from = ckpt_dir / "latest.pt"
    best_loss = float("inf")
    best_meta_p = ckpt_dir / "best.json"
    if resume and best_meta_p.exists():
        try:
            best_loss = float(json.loads(best_meta_p.read_text())["eval_loss"])
        except Exception:
            pass
    if resume_from is not None:
        print(f"Resuming from {resume_from}", flush=True)
        try:
            start_step, _ = load_ckpt(resume_from, model, opt, scaler, device)
            print(f"resumed at step={start_step}", flush=True)
        except Exception as e:
            print(f"WARNING: resume failed ({e}); starting fresh", flush=True)
            start_step = 0

    # LR schedule: linear warmup then cosine
    warmup = 200
    total_budget_steps = args.steps  # may be None

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        if total_budget_steps:
            progress = (step - warmup) / max(1, total_budget_steps - warmup)
            progress = min(max(progress, 0.0), 1.0)
            return args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1 + math.cos(math.pi * progress))
        return args.lr

    t0 = time.time()
    deadline = t0 + args.hours * 3600
    last_ckpt = t0
    step = start_step
    rng = np.random.default_rng(args.seed + start_step)
    model.train()
    opt.zero_grad(set_to_none=True)
    running = 0.0
    micro = 0
    bad_evals = 0
    stop_early = False
    ck_meta = {"attn": args.attn, "arch": arch, "vocab_size": vocab,
               "n_params": n_params, "preset": args.preset}

    print(
        f"train start step={step} hours={args.hours} steps={args.steps} "
        f"batch={args.batch_size} accum={args.grad_accum}",
        flush=True,
    )

    while True:
        if args.steps is not None and step >= args.steps:
            break
        if time.time() >= deadline:
            print("time budget reached", flush=True)
            break

        x, y = train_ds.get_batch_rand(args.batch_size, rng, device)
        with autocast(device_type=device.type if hasattr(device, "type") else ("cuda" if use_amp else "cpu"), enabled=use_amp):
            _, loss = model(x, y)
            loss = loss / args.grad_accum
        scaler.scale(loss).backward()
        running += float(loss.item()) * args.grad_accum
        micro += 1

        if micro % args.grad_accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0:
                # running sums undivided microbatch losses; there are
                # log_every * grad_accum micros between logs
                avg = running / (args.log_every * args.grad_accum)
                running = 0.0
                elapsed = time.time() - t0
                print(
                    f"step {step} loss={avg:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                    f"elapsed={elapsed/60:.1f}m",
                    flush=True,
                )

            if step % args.eval_every == 0:
                el, ppl = eval_loss(model, val_ds, device, use_amp=use_amp, batch_size=min(4, args.batch_size))
                print(f"  eval loss={el:.4f} ppl={ppl:.2f}", flush=True)
                if el < best_loss - args.min_delta:
                    best_loss = el
                    bad_evals = 0
                    ok = save_ckpt(ckpt_dir / "best.pt", model, opt, scaler, step,
                                   meta=dict(ck_meta, eval_loss=el), rotate=False,
                                   model_only=not args.best_full, fp16=not args.best_full)
                    if ok:
                        best_meta_p.write_text(json.dumps({"step": step, "eval_loss": el}))
                        print(f"  new best {el:.4f} -> best.pt", flush=True)
                else:
                    bad_evals += 1
                    print(f"  no improvement ({bad_evals}/{args.patience}); best={best_loss:.4f}", flush=True)
                    if args.patience and bad_evals >= args.patience:
                        print("early stopping: val loss stopped improving", flush=True)
                        stop_early = True

            if (time.time() - last_ckpt) >= args.ckpt_minutes * 60:
                ckpt_path = ckpt_dir / f"step_{step}.pt"
                if save_ckpt(ckpt_path, model, opt, scaler, step, meta=ck_meta, keep=args.keep_ckpts):
                    print(f"  checkpoint -> {ckpt_path}", flush=True)
                last_ckpt = time.time()

            if stop_early:
                break

    # final ckpt + eval + samples
    ckpt_path = ckpt_dir / f"step_{step}.pt"
    save_ckpt(ckpt_path, model, opt, scaler, step, meta=ck_meta, keep=args.keep_ckpts)
    el, ppl = eval_loss(model, val_ds, device, use_amp=use_amp, batch_size=min(4, args.batch_size))
    print(f"FINAL eval loss={el:.4f} ppl={ppl:.2f} steps={step} params={n_params:,}", flush=True)

    samples = {}
    for prompt in ["what's up", "who wrote Dracula?", "hi, who are you?"]:
        try:
            text = sample_reply(model, tok, prompt, device)
        except Exception as e:
            text = f"<error: {e}>"
        samples[prompt] = text
        print(f"SAMPLE << {prompt} >> {text[:300]}", flush=True)

    summary = {
        "steps": step,
        "eval_loss": el,
        "eval_ppl": ppl,
        "n_params": n_params,
        "attn": args.attn,
        "arch": arch,
        "device": str(device),
        "amp": use_amp,
        "elapsed_sec": time.time() - t0,
        "checkpoint": str(ckpt_path),
        "best_eval_loss": best_loss if best_loss != float("inf") else None,
        "best_checkpoint": str(ckpt_dir / "best.pt") if (ckpt_dir / "best.pt").exists() else None,
        "early_stopped": stop_early,
        "samples": samples,
        "note": "Classical simulation; quantum attn is math on GPU/CPU, not quantum hardware.",
    }
    (ckpt_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {ckpt_dir / 'train_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
