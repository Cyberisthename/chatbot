"""Plain and quantum-inspired multi-head attention (PyTorch).

Quantum path: asymmetric complex unitaries on Q vs K, softmax on Re(scores).
Classical GPU/CPU simulation — not quantum hardware.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PlainMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim**-0.5

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # Prefer fused SDPA when available (faster on GPU)
        if hasattr(F, "scaled_dot_product_attention") and attn_mask is None:
            # causal via is_causal
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=self.dropout.p if self.training else 0.0, is_causal=True
            )
        else:
            scores = (q @ k.transpose(-2, -1)) * self.scale
            causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            scores = scores.masked_fill(~causal, float("-inf"))
            if attn_mask is not None:
                scores = scores.masked_fill(attn_mask == 0, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = self.dropout(weights)
            out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class QuantumMultiHeadAttention(nn.Module):
    """Asymmetric complex unitary rotations on Q/K; softmax on real part of scores."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, seed: Optional[int] = None):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim**-0.5

        # Fixed complex unitaries (buffers, not trained — matches numpy design)
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(seed)
        Uq_real, Uq_imag, Uk_real, Uk_imag = [], [], [], []
        for _ in range(n_heads):
            Uq = self._complex_unitary(self.head_dim, g)
            Uk = self._complex_unitary(self.head_dim, g)
            Uq_real.append(Uq.real)
            Uq_imag.append(Uq.imag)
            Uk_real.append(Uk.real)
            Uk_imag.append(Uk.imag)
        self.register_buffer("Uq_real", torch.stack(Uq_real))  # [H, Dh, Dh]
        self.register_buffer("Uq_imag", torch.stack(Uq_imag))
        self.register_buffer("Uk_real", torch.stack(Uk_real))
        self.register_buffer("Uk_imag", torch.stack(Uk_imag))

    @staticmethod
    def _complex_unitary(n: int, g: torch.Generator) -> torch.Tensor:
        A = torch.randn(n, n, generator=g) + 1j * torch.randn(n, n, generator=g)
        Q, R = torch.linalg.qr(A)
        d = torch.diagonal(R)
        ph = d / (d.abs() + 1e-12)
        return Q * ph

    def _apply_U(self, x: torch.Tensor, Ur: torch.Tensor, Ui: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x real [B,H,T,Dh]; apply conj-transpose unitary → complex (real, imag)."""
        # (x @ U^H) = x @ (Ur - i Ui)^T = x @ Ur.T - i (x @ Ui.T)  wait:
        # U^H = conj(U).T = Ur.T - i Ui.T
        # x @ U^H = x@Ur.T - i (x@Ui.T)
        xr = x @ Ur.transpose(-2, -1)
        xi = -(x @ Ui.transpose(-2, -1))
        return xr, xi

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2)  # [B,H,T,Dh]
        k = self.k_proj(x).view(B, T, H, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2)

        # Broadcast unitaries: [H,Dh,Dh] over batch
        Uq_r = self.Uq_real  # [H,Dh,Dh]
        Uq_i = self.Uq_imag
        Uk_r = self.Uk_real
        Uk_i = self.Uk_imag

        # Apply per-head: reshape to [B*H, T, Dh] @ [H,Dh,Dh] via einsum
        # qr = q @ Uq^H
        qr = torch.einsum("bhtd,hde->bhte", q, Uq_r.transpose(-2, -1))
        qi = -torch.einsum("bhtd,hde->bhte", q, Uq_i.transpose(-2, -1))
        kr = torch.einsum("bhtd,hde->bhte", k, Uk_r.transpose(-2, -1))
        ki = -torch.einsum("bhtd,hde->bhte", k, Uk_i.transpose(-2, -1))

        # Complex scores: q @ conj(k)^T → Re = qr@kr.T + qi@ki.T
        scores_r = torch.einsum("bhte,bhse->bhts", qr, kr) + torch.einsum("bhte,bhse->bhts", qi, ki)
        scores = scores_r * self.scale

        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal, float("-inf"))
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)
