#!/usr/bin/env python3
"""Tiny CPU smoke test for SFT3 LoRA wrap / KL / adapter I/O. Does not train SFT3 and does not touch live JARVIS."""
from __future__ import annotations

import json, math, os, sys, time, hashlib, gc, tempfile, shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lora_wrap import (
    apply_lora, set_lora_enabled, adapter_parameters, adapter_state_dict,
    load_adapter_state, kl_div_assistant, EXPECTED_LORA_PARAMS, EXPECTED_BASE_PARAMS,
    LORA_R, LORA_ALPHA, LORA_DROPOUT,
)

CKPT = Path('/workspace/jarvis/checkpoints/medium_sft_800/best.pt')
TOK = Path('/workspace/jarvis/kaggle_upload/sft2/local_fixture/input/r1_output/tokenizer.json')
SOURCE_SHA = '7b0539215c441e522e690f12152e24b96abe26f7ed4ef36b63e67333307ad623'
ARCH = dict(d_model=1024, n_layers=24, n_heads=16, d_ff=4096, max_seq_len=512)
SEED = 4242
OUT = HERE / 'SMOKE_TEST.log'

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def count_parameters(model, trainable_only=True):
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def load_transformer():
    # Use the exact model source baked into the launch notebook (cell 3).
    nb = json.loads((HERE / 'jarvis_medium_human_sft3_LAUNCH.ipynb').read_text())
    src = nb['cells'][3]['source']
    if isinstance(src, list):
        src = ''.join(src)
    g = {}
    exec(src, g)  # noqa: S102 — isolated model class load for the smoke test
    return g['JarvisTransformer']

def base_sum(model):
    s = 0.0
    for n, p in model.named_parameters():
        if n.endswith('lora_A') or n.endswith('lora_B'):
            continue
        s += float(p.detach().float().abs().sum())
    return s

def main():
    t0 = time.monotonic()
    lines = []
    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    log(f'SFT3 CPU smoke start {datetime.now(ZoneInfo("America/New_York")).isoformat()}')
    prereg = sha(HERE/'PREREG.md')
    want = (HERE/'PREREG.sha256').read_text().split()[0]
    assert prereg == want, f'PREREG hash moved: {prereg} vs {want}'
    log(f'PREREG sha256 still {prereg}')
    assert sha(CKPT) == SOURCE_SHA, 'SFT-800 hash mismatch'
    assert CKPT.is_file() and TOK.is_file()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device('cpu')

    JarvisTransformer = load_transformer()
    ck = torch.load(CKPT, map_location='cpu', weights_only=True, mmap=True)
    assert ck['stage']=='human_sft' and ck['step']==800 and ck['meta']['attn']=='plain'
    sd = {k: v.float() for k, v in ck['model'].items()}

    teacher = JarvisTransformer(vocab_size=16000, attn='plain', gradient_checkpointing=False, **ARCH)
    teacher.load_state_dict(sd, strict=True)
    assert count_parameters(teacher, False) == EXPECTED_BASE_PARAMS
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    student = JarvisTransformer(vocab_size=16000, attn='plain', gradient_checkpointing=False, **ARCH)
    student.load_state_dict(sd, strict=True)
    assert count_parameters(student, False) == EXPECTED_BASE_PARAMS
    torch.manual_seed(SEED)
    apply_lora(student, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
    trainable = count_parameters(student, True)
    total = count_parameters(student, False)
    log(f'trainable={trainable} total_after_wrap={total}')
    assert trainable == EXPECTED_LORA_PARAMS, trainable
    assert total == EXPECTED_BASE_PARAMS + EXPECTED_LORA_PARAMS, total
    frozen_ok = all(
        (not p.requires_grad) if not (n.endswith('lora_A') or n.endswith('lora_B')) else p.requires_grad
        for n, p in student.named_parameters()
    )
    assert frozen_ok, 'base not fully frozen or LoRA not trainable'
    log('PASS freeze + trainable count')

    # short batch of owned-vocab ids (BOS + a few tokens)
    x = torch.tensor([[1, 15, 22, 40, 80, 120, 200, 350]], dtype=torch.long)
    y = torch.tensor([[15, 22, 40, 80, 120, 200, 350, -100]], dtype=torch.long)

    student.eval()
    set_lora_enabled(student, False)
    with torch.no_grad():
        off, _ = student(x)
        tlog, _ = teacher(x)
    assert torch.allclose(off, tlog, atol=0, rtol=0) or torch.equal(off, tlog) or torch.allclose(off.float(), tlog.float(), atol=1e-6, rtol=0)
    # Prefer exact equality in fp32
    max_off = float((off.float() - tlog.float()).abs().max())
    log(f'adapter-disabled vs teacher max_abs={max_off}')
    assert max_off == 0.0, max_off
    log('PASS adapter disabled == SFT-800 exactly')

    set_lora_enabled(student, True)
    with torch.no_grad():
        on0, _ = student(x)
    max_on = float((on0.float() - tlog.float()).abs().max())
    log(f'zero-init LoRA vs teacher max_abs={max_on}')
    assert max_on == 0.0, max_on
    k0 = float(kl_div_assistant(on0, tlog, y, 1.0))
    log(f'KL at init={k0}')
    assert k0 <= 1e-6, k0  # softmax/KL numerics; logits already matched exactly
    log('PASS zero-init forward + KL~0')

    # a few adapter-only steps; force a visible KL after the first update
    student.train()
    set_lora_enabled(student, True)
    frozen = base_sum(student)
    opt = torch.optim.AdamW(adapter_parameters(student), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)
    last_kl = 0.0
    last_ce = 0.0
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        logits, _ = student(x)
        with torch.no_grad():
            t_logits, _ = teacher(x)
        ce = F.cross_entropy(logits.float().reshape(-1, 16000), y.reshape(-1), ignore_index=-100, reduction='sum')
        kl = kl_div_assistant(logits, t_logits, y, 1.0)
        assert torch.isfinite(ce) and torch.isfinite(kl)
        denom = int((y != -100).sum())
        loss = (ce + 0.5 * kl) / denom
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_parameters(student), 1.0)
        opt.step()
        last_kl = float(kl.detach())
        last_ce = float(ce.detach()) / denom
        log(f'step {step+1} ce={last_ce:.6f} kl={last_kl:.6f}')
    assert abs(base_sum(student) - frozen) == 0.0, 'base weights moved'
    log('PASS base unchanged after 3 adapter steps')
    assert last_kl > 0.0, 'KL term stayed zero after adapter updates (term not working)'
    log('PASS KL term is finite and becomes >0 once the adapter moves')

    student.eval()
    set_lora_enabled(student, True)
    with torch.no_grad():
        trained, _ = student(x)
    # trained should now differ from teacher
    diff = float((trained.float() - tlog.float()).abs().max())
    log(f'trained-vs-teacher max_abs={diff}')
    assert diff > 0.0

    tmp = Path(tempfile.mkdtemp(prefix='sft3smoke_'))
    try:
        path = tmp / 'adapter.pt'
        blob = {
            'adapter': adapter_state_dict(student),
            'source_sha256': SOURCE_SHA,
            'merged': False,
            'lora': {'r': LORA_R, 'alpha': LORA_ALPHA, 'dropout': LORA_DROPOUT},
        }
        torch.save(blob, path)
        fresh = JarvisTransformer(vocab_size=16000, attn='plain', gradient_checkpointing=False, **ARCH)
        fresh.load_state_dict(sd, strict=True)
        torch.manual_seed(SEED)
        apply_lora(fresh, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
        load_adapter_state(fresh, torch.load(path, map_location='cpu', weights_only=False)['adapter'])
        fresh.eval()
        set_lora_enabled(fresh, True)
        with torch.no_grad():
            reloaded, _ = fresh(x)
        max_rel = float((reloaded.float() - trained.float()).abs().max())
        log(f'save/load max_abs={max_rel}')
        assert max_rel == 0.0, max_rel
        log('PASS adapter save/load reproduces outputs')
        set_lora_enabled(fresh, False)
        with torch.no_grad():
            off2, _ = fresh(x)
        max_off2 = float((off2.float() - tlog.float()).abs().max())
        log(f'reloaded adapter-disabled vs teacher max_abs={max_off2}')
        assert max_off2 == 0.0, max_off2
        log('PASS reloaded adapter disabled == SFT-800 exactly')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    elapsed = time.monotonic() - t0
    log(f'ALL SMOKE CHECKS PASSED in {elapsed:.1f}s (America/New_York {datetime.now(ZoneInfo("America/New_York")).isoformat()})')
    OUT.write_text('\n'.join(lines) + '\n')
    return 0

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception:
        import traceback
        tb = traceback.format_exc()
        print(tb, flush=True)
        OUT.write_text(tb)
        raise
