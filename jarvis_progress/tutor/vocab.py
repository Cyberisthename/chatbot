"""Fixed whitespace vocab for the JARVIS tutor pilot (no external tokenizer)."""
from __future__ import annotations

from typing import List

SPECIAL = ["<pad>", "<bos>", "<eos>", "<sep>", "<unk>"]
BITS = ["0", "1"]
DIGITS = [str(i) for i in range(10)]
TASKS = ["COPY", "REV", "COUNT", "PARITY", "ADD", "MAP", "MEANS", "DEFINE", "QA"]
MARKERS = ["IN:", "OUT:", "EXPLAIN:", "ANSWER:", "STEP"]
# Bridge + Stage-2 words (static; teacher-owned)
WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "bit", "bits", "flip", "keep", "write", "read", "left", "right", "first", "last",
    "sum", "carry", "even", "odd", "count", "reverse", "copy", "means", "is", "a", "the",
    "of", "to", "and", "then", "next", "done", "each", "in", "order", "so", "answer",
    "what", "does", "mean", "neuron", "synapse", "axon", "dendrite", "brain", "cell",
    "memory", "signal", "pulse", "gate", "layer", "model", "learn", "teach", "tutor",
    "yes", "no", "true", "false", "because", "from", "end", "start", "input", "output",
    "string", "length", "number", "binary", "english", "word", "words", "definition",
    "a_nerve_cell", "a_connection", "a_wire_out", "a_wire_in", "the_organ", "a_unit",
    "stores_info", "a_message", "a_spike", "a_switch", "a_stack", "a_network",
    "to_improve", "to_instruct", "a_teacher",
]

# Compact definition answers used by Stage 2 (single-token or multi-token phrases below)
DICT = {
    "neuron": ["a_nerve_cell"],
    "synapse": ["a_connection"],
    "axon": ["a_wire_out"],
    "dendrite": ["a_wire_in"],
    "brain": ["the_organ"],
    "cell": ["a_unit"],
    "memory": ["stores_info"],
    "signal": ["a_message"],
    "pulse": ["a_spike"],
    "gate": ["a_switch"],
    "layer": ["a_stack"],
    "model": ["a_network"],
    "learn": ["to_improve"],
    "teach": ["to_instruct"],
    "tutor": ["a_teacher"],
    "zero": ["0"],
    "one": ["1"],
    "bit": ["binary"],
}


def build_itos() -> List[str]:
    seen = set()
    out: List[str] = []
    for tok in SPECIAL + BITS + DIGITS + TASKS + MARKERS + WORDS:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    # also allow DICT values
    for vs in DICT.values():
        for t in vs:
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out


ITOS = build_itos()
STOI = {t: i for i, t in enumerate(ITOS)}
PAD_ID = STOI["<pad>"]
BOS_ID = STOI["<bos>"]
EOS_ID = STOI["<eos>"]
SEP_ID = STOI["<sep>"]
UNK_ID = STOI["<unk>"]
VOCAB_SIZE = len(ITOS)


def encode(tokens: List[str]) -> List[int]:
    return [STOI.get(t, UNK_ID) for t in tokens]


def decode(ids: List[int]) -> List[str]:
    return [ITOS[i] if 0 <= i < len(ITOS) else "<unk>" for i in ids]


def tokenize_line(text: str) -> List[str]:
    return text.strip().split()
