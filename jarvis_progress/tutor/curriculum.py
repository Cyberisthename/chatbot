"""Curriculum slices, example pools, held-out sets (DATA_SEED frozen)."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from teacher import Example, MAKERS

DATA_SEED = 0

# Prereg splits
TRAIN_LENGTHS = [2, 3, 4, 5, 6]
HELD_OUT_LENGTHS = [8, 10]
TRAIN_TASKS = ["COPY", "REV", "PARITY", "MAP", "MEANS", "DEFINE", "QA"]
HELD_OUT_TASKS = ["COUNT", "ADD"]

# Ordered curriculum slices for tutor / no_expl (task, lengths)
CURRICULUM_SLICES: List[Tuple[str, List[int]]] = [
    ("COPY", [2, 3]),
    ("COPY", [4, 5, 6]),
    ("REV", [2, 3]),
    ("REV", [4, 5, 6]),
    ("PARITY", [2, 3, 4]),
    ("PARITY", [5, 6]),
    ("MAP", [2, 3]),
    ("MAP", [4, 5, 6]),
    ("MEANS", [1]),
    ("DEFINE", [1]),
    ("QA", [1]),
]


def generate_pool(
    tasks: Sequence[str],
    lengths: Sequence[int],
    n_per: int,
    rng: random.Random,
) -> List[Example]:
    out: List[Example] = []
    for task in tasks:
        maker = MAKERS[task]
        for L in lengths:
            # MEANS/DEFINE/QA ignore length except MAP-like; still call with L
            for _ in range(n_per):
                if task in ("MEANS", "DEFINE", "QA"):
                    out.append(maker(rng))
                else:
                    out.append(maker(rng, L))
    return out


def build_datasets(n_train_per: int = 40, n_eval_per: int = 20) -> Dict:
    rng = random.Random(DATA_SEED)
    # Training pool: only TRAIN_TASKS × TRAIN_LENGTHS (MEANS/DEFINE/QA use length stub)
    train_pool: List[Example] = []
    for task, lens in CURRICULUM_SLICES:
        maker = MAKERS[task]
        for L in lens:
            for _ in range(n_train_per):
                if task in ("MEANS", "DEFINE", "QA"):
                    train_pool.append(maker(rng))
                else:
                    train_pool.append(maker(rng, L))

    # Slice index lists into train_pool
    slice_indices: List[List[int]] = []
    cursor = 0
    for task, lens in CURRICULUM_SLICES:
        n = n_train_per * len(lens)
        slice_indices.append(list(range(cursor, cursor + n)))
        cursor += n
    assert cursor == len(train_pool)

    id_probe = generate_pool(TRAIN_TASKS, TRAIN_LENGTHS, n_eval_per // 4 or 5, random.Random(DATA_SEED + 1))
    # keep probe modest
    id_probe = id_probe[:64]

    held_len = []
    for task in ["COPY", "REV", "PARITY"]:
        for L in HELD_OUT_LENGTHS:
            for _ in range(n_eval_per):
                held_len.append(MAKERS[task](rng, L))

    held_task = []
    for task in HELD_OUT_TASKS:
        for L in TRAIN_LENGTHS:
            for _ in range(n_eval_per):
                held_task.append(MAKERS[task](rng, L))

    return {
        "train_pool": train_pool,
        "slice_indices": slice_indices,
        "id_probe": id_probe,
        "held_out_lengths": held_len,
        "held_out_tasks": held_task,
        "curriculum_slices": CURRICULUM_SLICES,
    }


def example_to_dict(ex: Example) -> dict:
    return {
        "task": ex.task,
        "length": ex.length,
        "stage": ex.stage,
        "prompt_tokens": ex.prompt_tokens,
        "answer_tokens": ex.answer_tokens,
        "explain_tokens": ex.explain_tokens,
        "full_tokens": ex.full_tokens,
        "noexpl_tokens": ex.noexpl_tokens,
    }


def save_meta(path: Path, ds: Dict) -> None:
    meta = {
        "data_seed": DATA_SEED,
        "train_lengths": TRAIN_LENGTHS,
        "held_out_lengths": HELD_OUT_LENGTHS,
        "train_tasks": TRAIN_TASKS,
        "held_out_tasks": HELD_OUT_TASKS,
        "n_train": len(ds["train_pool"]),
        "n_id_probe": len(ds["id_probe"]),
        "n_held_len": len(ds["held_out_lengths"]),
        "n_held_task": len(ds["held_out_tasks"]),
        "curriculum_slices": [{"task": t, "lengths": lens} for t, lens in CURRICULUM_SLICES],
        "n_slices": len(CURRICULUM_SLICES),
    }
    path.write_text(json.dumps(meta, indent=2))
