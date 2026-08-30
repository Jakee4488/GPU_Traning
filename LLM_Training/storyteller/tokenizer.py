"""Byte-pair encoding (BPE) tokenizer, trained from scratch.

Canonical home for `BPETokenizer`, introduced in 06_tokenization.ipynb, following the
minbpe algorithm: start from raw UTF-8 bytes (256 base tokens), repeatedly merge the
most frequent adjacent pair into a new token id until a target vocab size is reached.
Deliberately not using the already-installed `tokenizers` (HuggingFace) library --
this course hand-rolls its own, matching the "minimal prerequisites, from scratch"
framing of the syllabus itself.
"""
import base64
import json
from collections import Counter


def get_pair_counts(ids):
    """Count every adjacent pair of token ids in `ids`."""
    counts = Counter()
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1
    return counts


def merge_pair(ids, pair, new_id):
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges = {}                              # (id1, id2) -> new_id, in learned order
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> its raw byte sequence

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256, "vocab_size must be at least 256 (the base byte vocabulary)"
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256
        for i in range(num_merges):
            counts = get_pair_counts(ids)
            if not counts:
                break
            pair = max(counts, key=counts.get)
            new_id = 256 + i
            ids = merge_pair(ids, pair, new_id)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (i + 1) % 50 == 0:
                print(f"merge {i+1}/{num_merges}: {pair} -> {new_id} "
                      f"({self.vocab[new_id]!r}, count {counts[pair]})")
        return ids

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = get_pair_counts(ids)
            # Merge in the same order they were learned: the pair with the lowest merge id.
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge_pair(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    @property
    def vocab_size(self):
        return len(self.vocab)

    def save(self, path):
        data = {
            "merges": [[list(pair), new_id] for pair, new_id in self.merges.items()],
            "vocab": {str(k): base64.b64encode(v).decode("ascii") for k, v in self.vocab.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        tok = cls()
        tok.vocab = {int(k): base64.b64decode(v) for k, v in data["vocab"].items()}
        tok.merges = {tuple(pair): new_id for pair, new_id in data["merges"]}
        return tok
