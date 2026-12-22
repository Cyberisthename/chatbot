"""Byte-level BPE via HuggingFace tokenizers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


class BPETokenizer:
    def __init__(self, tokenizer: Optional[Tokenizer] = None, vocab_size: int = 16000):
        self.vocab_size = vocab_size
        self.pad_id = 0
        self.eos_id = 1
        self.unk_id = 2
        if tokenizer is None:
            tok = Tokenizer(BPE(unk_token="<unk>"))
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.decoder = ByteLevelDecoder()
            self._tok = tok
        else:
            self._tok = tokenizer

    def train(self, texts: Iterable[str], vocab_size: Optional[int] = None) -> "BPETokenizer":
        vs = vocab_size or self.vocab_size
        trainer = BpeTrainer(
            vocab_size=vs,
            special_tokens=["<pad>", "<eos>", "<unk>"],
            show_progress=True,
            min_frequency=2,
        )
        self._tok.train_from_iterator(texts, trainer=trainer)
        self.pad_id = self._tok.token_to_id("<pad>") or 0
        self.eos_id = self._tok.token_to_id("<eos>") or 1
        self.unk_id = self._tok.token_to_id("<unk>") or 2
        self.vocab_size = self._tok.get_vocab_size()
        return self

    def encode(self, text: str, add_eos: bool = True) -> List[int]:
        ids = self._tok.encode(text).ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        ids = [i for i in ids if i != self.pad_id]
        return self._tok.decode(ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        self._tok.save(str(path))
        meta = {
            "pad_id": self.pad_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
            "vocab_size": self.vocab_size,
        }
        path.with_suffix(path.suffix + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        path = Path(path)
        tok = Tokenizer.from_file(str(path))
        obj = cls(tokenizer=tok)
        meta_p = path.with_suffix(path.suffix + ".meta.json")
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            obj.pad_id = meta["pad_id"]
            obj.eos_id = meta["eos_id"]
            obj.unk_id = meta["unk_id"]
            obj.vocab_size = meta["vocab_size"]
        else:
            obj.vocab_size = tok.get_vocab_size()
            obj.pad_id = tok.token_to_id("<pad>") or 0
            obj.eos_id = tok.token_to_id("<eos>") or 1
            obj.unk_id = tok.token_to_id("<unk>") or 2
        return obj
