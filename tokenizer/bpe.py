"""
Byte-Pair Encoding (BPE) tokenizer — built entirely from scratch.

Algorithm (Sennrich et al., 2016):
  1. Start with a vocabulary of all 256 raw bytes.
  2. Encode the training corpus as sequences of byte IDs.
  3. Repeatedly find the most frequent adjacent pair of token IDs,
     merge them into a new token, and record the merge rule.
  4. Repeat until vocab_size merges have been learned.

Encoding a new string:
  Apply the learned merge rules in order (greedy, left-to-right).

This gives us a vocabulary that balances character-level flexibility
(handles any Unicode via UTF-8 bytes) with word-level efficiency.
"""

import json
import regex as re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional


# GPT-2 style pre-tokenization pattern — splits on whitespace and punctuation
# before BPE, preventing merges across word boundaries.
GPT2_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""


class BPETokenizer:
    """
    Byte-level BPE tokenizer.
    Base vocabulary: 256 bytes (IDs 0-255).
    Learned merges are IDs 256, 257, ..., 256+num_merges-1.
    Special tokens are appended after that.
    """

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}   # (a, b) -> new_id
        self.vocab: dict[int, bytes] = {}              # id -> bytes
        self.vocab_size: int = 256
        self._compiled_pattern = re.compile(GPT2_SPLIT_PATTERN)

        # Special tokens
        self.special_tokens: dict[str, int] = {}
        self.PAD_TOKEN = "<|pad|>"
        self.BOS_TOKEN = "<|bos|>"
        self.EOS_TOKEN = "<|eos|>"

    # ── Training ─────────────────────────────────────────────────────────────

    def train(self, text: str, vocab_size: int, verbose: bool = True):
        """
        Learn BPE merges from a training corpus.

        Uses an occurrence index: pair_to_chunks[pair] = set of chunk indices
        that contain that pair. Each merge only visits those chunks rather than
        the full corpus, making this O(total_occurrences) instead of
        O(corpus_size × num_merges).
        """
        assert vocab_size >= 256, "vocab_size must be >= 256"
        num_merges = vocab_size - 256

        if verbose:
            print(f"  Pre-tokenizing corpus ({len(text):,} chars)...")
        chunks = re.findall(self._compiled_pattern, text)
        ids = [list(chunk.encode('utf-8')) for chunk in chunks]
        self.vocab = {i: bytes([i]) for i in range(256)}

        # Build initial pair counts + occurrence index — O(total_tokens)
        if verbose:
            print(f"  Building occurrence index ({len(ids):,} chunks)...")
        pair_counts: Counter = Counter()
        pair_to_chunks: dict = defaultdict(set)   # pair -> set of chunk indices
        for ci, chunk in enumerate(ids):
            for pair in zip(chunk[:-1], chunk[1:]):
                pair_counts[pair] += 1
                pair_to_chunks[pair].add(ci)

        for merge_idx in range(num_merges):
            # Find best pair — only look at pairs with positive count
            best_pair = max(
                (p for p in pair_counts if pair_counts[p] > 0),
                key=pair_counts.__getitem__,
                default=None,
            )
            if best_pair is None:
                break

            a, b = best_pair
            new_id = 256 + merge_idx
            freq = pair_counts[best_pair]

            # Only visit chunks that contain best_pair (occurrence index)
            for ci in list(pair_to_chunks.get(best_pair, [])):
                chunk = ids[ci]
                new_chunk = []
                i = 0
                while i < len(chunk):
                    if i < len(chunk) - 1 and chunk[i] == a and chunk[i + 1] == b:
                        # Update counts for left neighbor
                        if new_chunk:
                            prev = new_chunk[-1]
                            pair_counts[(prev, a)] -= 1
                            pair_to_chunks[(prev, a)].discard(ci)
                            pair_counts[(prev, new_id)] += 1
                            pair_to_chunks[(prev, new_id)].add(ci)
                        # Update counts for right neighbor
                        if i + 2 < len(chunk):
                            nxt = chunk[i + 2]
                            pair_counts[(b, nxt)] -= 1
                            pair_to_chunks[(b, nxt)].discard(ci)
                            pair_counts[(new_id, nxt)] += 1
                            pair_to_chunks[(new_id, nxt)].add(ci)
                        new_chunk.append(new_id)
                        i += 2
                    else:
                        new_chunk.append(chunk[i])
                        i += 1
                ids[ci] = new_chunk

            # Remove merged pair from both structures
            del pair_counts[best_pair]
            pair_to_chunks.pop(best_pair, None)

            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

            if verbose and (merge_idx + 1) % 500 == 0:
                print(f"  Merge {merge_idx+1}/{num_merges} | "
                      f"pair={best_pair} -> {new_id} | freq={freq}")

        self._add_special_tokens()
        self.vocab_size = len(self.vocab)
        if verbose:
            print(f"BPE training complete. Vocab size: {self.vocab_size}")

    def _merge(self, ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        """Replace all occurrences of `pair` in `ids` with `new_id`."""
        result = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                result.append(new_id)
                i += 2
            else:
                result.append(ids[i])
                i += 1
        return result

    def _add_special_tokens(self):
        next_id = 256 + len(self.merges)
        for token in [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]:
            self.special_tokens[token] = next_id
            self.vocab[next_id] = token.encode('utf-8')
            next_id += 1

    # ── Encode / Decode ──────────────────────────────────────────────────────

    def _encode_chunk(self, chunk_ids: list[int]) -> list[int]:
        """
        Encode one pre-tokenized chunk using a greedy priority-queue approach.

        At each step, find the pair whose merge was learned earliest (lowest new_id)
        and apply it. Repeat until no applicable merges remain.
        Chunks are 3-15 bytes on average, so O(n²) here is cheap in practice —
        and vastly faster than the old O(n × num_merges) approach.
        """
        while len(chunk_ids) >= 2:
            # Find the applicable merge with the smallest new_id (= highest priority)
            best_new_id = None
            best_pos = -1
            for i in range(len(chunk_ids) - 1):
                pair = (chunk_ids[i], chunk_ids[i + 1])
                nid = self.merges.get(pair)
                if nid is not None and (best_new_id is None or nid < best_new_id):
                    best_new_id = nid
                    best_pos = i
            if best_pos == -1:
                break
            a, b = chunk_ids[best_pos], chunk_ids[best_pos + 1]
            chunk_ids = self._merge(chunk_ids, (a, b), best_new_id)
        return chunk_ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode a string to a list of token IDs."""
        chunks = re.findall(self._compiled_pattern, text)
        ids = []
        for chunk in chunks:
            chunk_ids = list(chunk.encode('utf-8'))
            chunk_ids = self._encode_chunk(chunk_ids)
            ids.extend(chunk_ids)

        if add_special_tokens:
            ids = [self.special_tokens[self.BOS_TOKEN]] + ids + [self.special_tokens[self.EOS_TOKEN]]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode a list of token IDs back to a string."""
        special_ids = set(self.special_tokens.values())
        byte_list = []
        for i in ids:
            if skip_special_tokens and i in special_ids:
                continue
            byte_list.append(self.vocab.get(i, b''))
        return b''.join(byte_list).decode('utf-8', errors='replace')

    @property
    def pad_id(self) -> int:
        return self.special_tokens[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.special_tokens[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.special_tokens[self.EOS_TOKEN]

    # ── Save / Load ──────────────────────────────────────────────────────────

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            'merges': [[a, b, c] for (a, b), c in self.merges.items()],
            'vocab': {str(k): list(v) for k, v in self.vocab.items()},
            'special_tokens': self.special_tokens,
            'vocab_size': self.vocab_size,
        }
        with open(path, 'w') as f:
            json.dump(data, f)
        print(f"Tokenizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        with open(path) as f:
            data = json.load(f)
        tok = cls()
        tok.merges = {(a, b): c for a, b, c in data['merges']}
        tok.vocab = {int(k): bytes(v) for k, v in data['vocab'].items()}
        tok.special_tokens = data['special_tokens']
        tok.vocab_size = data['vocab_size']
        print(f"Tokenizer loaded: vocab_size={tok.vocab_size}")
        return tok
