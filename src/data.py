"""TinyStories data pipeline.

We use a small BPE tokenizer (~8K vocab) trained on a subset of TinyStories.
This keeps the embedding table small and lets a 50M-param model spend its
capacity on the Transformer rather than vocabulary.

Two modes:
  - quick:  loads ~1MB locally for unit / smoke purposes.
  - full :  streams TinyStories from HuggingFace `roneneldan/TinyStories`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import json
import random
import sys

import torch

# Reserved IDs
PAD_ID = 0
MASK_ID = 1
BOS_ID = 2
EOS_ID = 3
RESERVED = 4


# ---------------------------------------------------------------------------
# Tokenizer (BPE via the `tokenizers` library — fast, no transformers dep)
# ---------------------------------------------------------------------------
def train_bpe(corpus_iter, vocab_size: int = 8000, save_path: str | Path = "data/tokenizer.json"):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<mask>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus_iter, trainer=trainer)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(save_path))
    return tok


def load_tokenizer(path: str | Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


# ---------------------------------------------------------------------------
# TinyStories streaming
# ---------------------------------------------------------------------------
def stream_tinystories(split: str = "train") -> Iterator[str]:
    """Yields text strings from TinyStories. Uses HuggingFace `datasets`."""
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    for ex in ds:
        text = ex["text"].strip()
        if text:
            yield text


# ---------------------------------------------------------------------------
# Pretokenize → packed binary
# ---------------------------------------------------------------------------
def pretokenize_to_bin(
    tok, text_iter, out_path: str | Path, max_tokens: int = 50_000_000
) -> int:
    """Tokenize a stream of strings; pack to a single 1-D uint16 file.
    Returns total tokens written."""
    import numpy as np
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_path, "wb")
    total = 0
    buf = []
    for text in text_iter:
        ids = tok.encode(text).ids
        ids = [BOS_ID] + ids + [EOS_ID]
        buf.extend(ids)
        if len(buf) >= 1_000_000:
            arr = np.asarray(buf, dtype=np.uint16)
            f.write(arr.tobytes())
            total += len(buf)
            buf = []
            if total >= max_tokens:
                break
    if buf:
        arr = np.asarray(buf, dtype=np.uint16)
        f.write(arr.tobytes())
        total += len(buf)
    f.close()
    return total


# ---------------------------------------------------------------------------
# Memory-mapped sampler (fast, low-RAM)
# ---------------------------------------------------------------------------
class PackedDataset:
    def __init__(self, bin_path: str | Path, seq_len: int = 256):
        import numpy as np
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.data) - self.seq_len - 1)

    def sample(self, batch_size: int, generator=None) -> torch.Tensor:
        import numpy as np
        n = len(self)
        if n <= 0:
            raise RuntimeError("Dataset too small for seq_len")
        if generator is not None:
            ix = torch.randint(0, n, (batch_size,), generator=generator).numpy()
        else:
            ix = np.random.randint(0, n, size=batch_size)
        out = np.stack([self.data[i : i + self.seq_len].astype(np.int64) for i in ix])
        return torch.from_numpy(out)


# ---------------------------------------------------------------------------
# Convenience: make_or_load
# ---------------------------------------------------------------------------
def prepare_tinystories(
    cache_dir: str | Path = "data",
    vocab_size: int = 8000,
    train_max_tokens: int = 50_000_000,
    val_max_tokens: int = 1_000_000,
    train_corpus_size: int = 200_000,
):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    train_bin = cache_dir / "train.bin"
    val_bin = cache_dir / "val.bin"
    if not tok_path.exists():
        print(f"[data] training BPE tokenizer (vocab={vocab_size}) on {train_corpus_size} stories…")
        corpus = []
        for i, t in enumerate(stream_tinystories("train")):
            corpus.append(t)
            if len(corpus) >= train_corpus_size:
                break
        train_bpe(iter(corpus), vocab_size=vocab_size, save_path=tok_path)
    tok = load_tokenizer(tok_path)
    if not train_bin.exists():
        print(f"[data] pretokenizing TRAIN to {train_bin} (cap {train_max_tokens:,} tokens)…")
        n = pretokenize_to_bin(tok, stream_tinystories("train"), train_bin, train_max_tokens)
        print(f"[data] wrote {n:,} tokens.")
    if not val_bin.exists():
        print(f"[data] pretokenizing VAL to {val_bin} (cap {val_max_tokens:,} tokens)…")
        n = pretokenize_to_bin(tok, stream_tinystories("validation"), val_bin, val_max_tokens)
        print(f"[data] wrote {n:,} tokens.")
    return tok, train_bin, val_bin


if __name__ == "__main__":
    # Smoke-test the pipeline (downloads ~few MB)
    tok, tr, va = prepare_tinystories(train_max_tokens=200_000, val_max_tokens=20_000,
                                       train_corpus_size=2000)
    print("vocab size:", tok.get_vocab_size())
    ds = PackedDataset(tr, seq_len=128)
    print("train tokens:", len(ds))
    print("sample shape:", ds.sample(4).shape)
