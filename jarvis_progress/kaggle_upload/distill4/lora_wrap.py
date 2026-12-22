"""Custom LoRA wrap for owned JarvisTransformer. No PEFT / no HF downloads."""
from __future__ import annotations

import math
from typing import Dict, Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'fc1', 'fc2')
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
EXPECTED_LORA_PARAMS = 7_077_888
EXPECTED_BASE_PARAMS = 319_121_408
EXPECTED_TOTAL_AFTER_WRAP = EXPECTED_BASE_PARAMS + EXPECTED_LORA_PARAMS  # 326199296


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = LORA_R, alpha: int = LORA_ALPHA, dropout: float = LORA_DROPOUT):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('LoRALinear wraps nn.Linear')
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout)
        self.enabled = True
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + self.scaling * (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t())


def apply_lora(model: nn.Module, r: int = LORA_R, alpha: int = LORA_ALPHA, dropout: float = LORA_DROPOUT) -> nn.Module:
    for module in model.modules():
        for name, child in list(module.named_children()):
            if name in LORA_TARGETS and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
    for name, p in model.named_parameters():
        p.requires_grad = name.endswith('lora_A') or name.endswith('lora_B')
    return model


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = bool(enabled)


def lora_parameter_names(model: nn.Module) -> List[str]:
    return [n for n, _ in model.named_parameters() if n.endswith('lora_A') or n.endswith('lora_B')]


def adapter_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for n, p in model.named_parameters() if n.endswith('lora_A') or n.endswith('lora_B')]


def adapter_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items() if k.endswith('lora_A') or k.endswith('lora_B')}


def load_adapter_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    missing = [k for k in lora_parameter_names(model) if k not in state]
    extra = [k for k in state if not (k.endswith('lora_A') or k.endswith('lora_B'))]
    if missing or extra:
        raise RuntimeError(f'adapter state mismatch missing={missing[:8]} extra={extra[:8]}')
    cur = model.state_dict()
    for k, v in state.items():
        cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))


def freeze_non_lora(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = name.endswith('lora_A') or name.endswith('lora_B')


def kl_div_assistant(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sum of T^2 * KL(student || teacher) over assistant tokens (targets != -100)."""
    T = float(temperature)
    mask = targets != -100
    s = F.log_softmax(student_logits.float() / T, dim=-1)
    t = F.softmax(teacher_logits.float() / T, dim=-1)
    kl = F.kl_div(s, t, reduction='none').sum(-1)  # [B,S]
    return (kl * mask).sum() * (T * T)
