"""Programmatic teacher: generate problems, worked explanations, grade answers."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from vocab import DICT, encode

BIT = ["0", "1"]
NUM_WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen"]


@dataclass
class Example:
    task: str
    length: int
    stage: int
    prompt_tokens: List[str]      # up to and including ANSWER:
    answer_tokens: List[str]      # gold answer only
    explain_tokens: List[str]     # worked explanation (may be empty)
    full_tokens: List[str]        # bos ... eos with explain
    noexpl_tokens: List[str]      # bos ... eos without explain


def _bits(rng: random.Random, n: int) -> List[str]:
    return [rng.choice(BIT) for _ in range(n)]


def explain_copy(seq: Sequence[str]) -> List[str]:
    out = ["EXPLAIN:", "write", "each", "bit", "in", "order", ":"]
    for i, b in enumerate(seq):
        if i:
            out.append("then")
        out.append(b)
    return out


def explain_rev(seq: Sequence[str]) -> List[str]:
    out = ["EXPLAIN:", "write", "bits", "right", "to", "left", ":"]
    for i, b in enumerate(reversed(seq)):
        if i:
            out.append("then")
        out.append(b)
    return out


def explain_parity(seq: Sequence[str]) -> List[str]:
    ones = sum(1 for b in seq if b == "1")
    ans = "1" if ones % 2 else "0"
    return [
        "EXPLAIN:", "count", "one", "bits", ":", str(ones),
        "then", "parity", "is", "odd" if ones % 2 else "even",
        "so", "answer", ans,
    ]


def explain_count(seq: Sequence[str]) -> List[str]:
    ones = sum(1 for b in seq if b == "1")
    return ["EXPLAIN:", "count", "one", "bits", ":", str(ones), "so", "answer", str(ones)]


def explain_add(a: Sequence[str], b: Sequence[str], s: Sequence[str]) -> List[str]:
    out = ["EXPLAIN:", "sum", "bit", "by", "bit", "from", "right", ":"]
    # brief: show final sum bits
    for i, bit in enumerate(s):
        if i:
            out.append("then")
        out.append(bit)
    return out


def explain_map(seq: Sequence[str]) -> List[str]:
    out = ["EXPLAIN:", "each", "bit", "means", "a", "word", ":"]
    for i, b in enumerate(seq):
        if i:
            out.append("then")
        out += [b, "means", "zero" if b == "0" else "one"]
    return out


def _pack(task: str, inp: List[str], explain: List[str], answer: List[str], stage: int, length: int) -> Example:
    prompt = ["<bos>", task, "IN:"] + list(inp) + ["<sep>", "ANSWER:"]
    full = ["<bos>", task, "IN:"] + list(inp) + ["<sep>"] + explain + ["<sep>", "ANSWER:"] + answer + ["<eos>"]
    noexpl = ["<bos>", task, "IN:"] + list(inp) + ["<sep>", "ANSWER:"] + answer + ["<eos>"]
    return Example(
        task=task,
        length=length,
        stage=stage,
        prompt_tokens=prompt,
        answer_tokens=list(answer),
        explain_tokens=list(explain),
        full_tokens=full,
        noexpl_tokens=noexpl,
    )


def make_copy(rng: random.Random, n: int) -> Example:
    seq = _bits(rng, n)
    return _pack("COPY", seq, explain_copy(seq), seq, stage=0, length=n)


def make_rev(rng: random.Random, n: int) -> Example:
    seq = _bits(rng, n)
    return _pack("REV", seq, explain_rev(seq), list(reversed(seq)), stage=0, length=n)


def make_parity(rng: random.Random, n: int) -> Example:
    seq = _bits(rng, n)
    ones = sum(1 for b in seq if b == "1")
    ans = ["1" if ones % 2 else "0"]
    return _pack("PARITY", seq, explain_parity(seq), ans, stage=0, length=n)


def make_count(rng: random.Random, n: int) -> Example:
    seq = _bits(rng, n)
    ones = sum(1 for b in seq if b == "1")
    return _pack("COUNT", seq, explain_count(seq), [str(ones)], stage=0, length=n)


def make_add(rng: random.Random, n: int) -> Example:
    # two n-bit numbers, answer as (n+1)-bit sum (no wrap)
    a = _bits(rng, n)
    b = _bits(rng, n)
    ai = int("".join(a), 2)
    bi = int("".join(b), 2)
    s = ai + bi
    width = n + 1
    sbits = format(s, f"0{width}b")
    ans = list(sbits)
    inp = list(a) + ["+"] + list(b) if False else list(a) + ["and"] + list(b)
    # '+' not in vocab — use 'and' as separator between addends
    return _pack("ADD", list(a) + ["and"] + list(b), explain_add(a, b, ans), ans, stage=0, length=n)


def make_map(rng: random.Random, n: int) -> Example:
    seq = _bits(rng, n)
    ans = ["zero" if b == "0" else "one" for b in seq]
    return _pack("MAP", seq, explain_map(seq), ans, stage=1, length=n)


def make_means(rng: random.Random, n: int = 1) -> Example:
    b = rng.choice(BIT)
    word = "zero" if b == "0" else "one"
    explain = ["EXPLAIN:", b, "means", word]
    # prompt form: MEANS IN: 0 → answer zero
    return _pack("MEANS", [b], explain, [word], stage=1, length=1)


def make_define(rng: random.Random, n: int = 1) -> Example:
    word = rng.choice(list(DICT.keys()))
    ans = list(DICT[word])
    explain = ["EXPLAIN:", "definition", "of", word, "is"] + ans
    return _pack("DEFINE", [word], explain, ans, stage=2, length=1)


def make_qa(rng: random.Random, n: int = 1) -> Example:
    # "what does X mean" templated
    word = rng.choice(list(DICT.keys()))
    ans = list(DICT[word])
    explain = ["EXPLAIN:", word, "means"] + ans
    # encode question words as input
    inp = ["what", "does", word, "mean"]
    return _pack("QA", inp, explain, ans, stage=2, length=1)


MAKERS = {
    "COPY": make_copy,
    "REV": make_rev,
    "PARITY": make_parity,
    "COUNT": make_count,
    "ADD": make_add,
    "MAP": make_map,
    "MEANS": make_means,
    "DEFINE": make_define,
    "QA": make_qa,
}


def grade_exact(pred: Sequence[str], gold: Sequence[str]) -> bool:
    # trim at eos if present
    pred = [t for t in pred if t not in ("<eos>", "<pad>")]
    gold = list(gold)
    return pred == gold


def extract_answer_from_generation(tokens: Sequence[str]) -> List[str]:
    """Take tokens after ANSWER: until eos/pad/sep."""
    toks = list(tokens)
    if "ANSWER:" in toks:
        i = toks.index("ANSWER:") + 1
        toks = toks[i:]
    out = []
    for t in toks:
        if t in ("<eos>", "<pad>", "<sep>", "EXPLAIN:"):
            break
        out.append(t)
    return out
