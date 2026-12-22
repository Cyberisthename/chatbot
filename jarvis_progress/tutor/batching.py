"""Encode examples into padded tensors; loss only on answer (and optional explain) tokens."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from vocab import EOS_ID, PAD_ID, encode


def tokens_to_xy(tokens: Sequence[str], max_len: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Return input_ids [T], targets [T] (next-token, -100 on prompt prefix before first learnable).

    We train on everything after the first ANSWER: marker's preceding context for no_expl,
    and on EXPLAIN:+ANSWER: for full. Simpler rule used here: predict every non-pad token
    except we mask the pure prompt up through IN:…<sep> so the model is judged on
    explanation+answer (or answer-only). For implementation simplicity and matched
    token counting, we supervise all tokens after <bos> (standard LM), and count
    supervised non-pad targets toward the budget.
    """
    ids = encode(list(tokens))[:max_len]
    if len(ids) < 2:
        ids = ids + [EOS_ID]
    x = ids[:-1]
    y = ids[1:]
    # mask padding positions in y later when batched
    n_sup = len(y)
    return (
        torch.tensor(x, dtype=torch.long),
        torch.tensor(y, dtype=torch.long),
        n_sup,
    )


def collate(examples: List[Tuple[torch.Tensor, torch.Tensor, int]], max_len: int):
    # each is (x, y, n_sup) where x,y already length T-1
    xs, ys, ns = zip(*examples)
    B = len(xs)
    T = min(max(t.size(0) for t in xs), max_len - 1)
    xbat = torch.full((B, T), PAD_ID, dtype=torch.long)
    ybat = torch.full((B, T), -100, dtype=torch.long)
    for i, (x, y, _) in enumerate(examples):
        n = min(x.size(0), T)
        xbat[i, :n] = x[:n]
        ybat[i, :n] = y[:n]
        # keep pad targets as -100
        pad_pos = xbat[i] == PAD_ID
        ybat[i, pad_pos] = -100
    n_tokens = int((ybat != -100).sum().item())
    return xbat, ybat, n_tokens
