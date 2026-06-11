"""
Dataset pipeline for Mini-CodeGPT.

Source: CodeSearchNet (Python split) via HuggingFace datasets.
Each sample is a Python function with docstring.

We concatenate all code into one long byte stream, then slice into
fixed-length chunks of `context_len + 1` tokens. The +1 lets us form
input/target pairs by shifting: input = chunk[:-1], target = chunk[1:].
This is the standard language-model next-token-prediction setup.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tokenizer.bpe import BPETokenizer
from tqdm import tqdm
from pathlib import Path
import json


def load_codesearchnet(split: str, language: str, max_samples: int) -> list[str]:
    """Download and return raw code strings from CodeSearchNet."""
    ds = load_dataset("code_search_net", language, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return [sample['whole_func_string'] for sample in ds]


def build_corpus(texts: list[str]) -> str:
    """Join all code snippets with a newline separator."""
    return "\n\n".join(texts)


class CodeDataset(Dataset):
    """
    Flat token dataset: one long sequence of token IDs, sliced into chunks.

    token_ids: the full concatenated corpus encoded as IDs
    chunk_size: context_len + 1 (we need one extra for the target shift)
    """

    def __init__(self, token_ids: list[int], chunk_size: int):
        self.ids = torch.tensor(token_ids, dtype=torch.long)
        self.chunk_size = chunk_size
        # Number of complete chunks we can extract
        self.n_chunks = (len(self.ids) - 1) // chunk_size

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int):
        start = idx * self.chunk_size
        chunk = self.ids[start: start + self.chunk_size + 1]
        x = chunk[:-1]   # input tokens
        y = chunk[1:]     # target tokens (shifted by 1)
        return x, y


def prepare_datasets(cfg: dict, tokenizer: BPETokenizer,
                     cache_dir: str = "data/cache"):
    """
    Full pipeline: download → tokenize → build train/val CodeDataset objects.

    Tokenization is cached to disk so re-runs are fast.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    lang = cfg['data']['language']
    chunk_size = cfg['data']['context_len']

    datasets = {}
    for split, max_samples_key in [('train', 'max_train_samples'),
                                    ('validation', 'max_val_samples')]:
        max_n = cfg['data'][max_samples_key]
        cache_path = Path(cache_dir) / f"{split}_{lang}_{max_n}_{cfg['tokenizer']['vocab_size']}.json"

        if cache_path.exists():
            print(f"Loading cached token IDs from {cache_path}")
            with open(cache_path) as f:
                token_ids = json.load(f)
        else:
            print(f"Downloading and tokenizing {split} split ({max_n} samples)...")
            texts = load_codesearchnet(split, lang, max_n)
            corpus = build_corpus(texts)
            print(f"  Corpus length: {len(corpus):,} characters")

            # Encode full corpus — BOS/EOS not added here; we use flat chunking
            token_ids = tokenizer.encode(corpus)
            print(f"  Token count: {len(token_ids):,}")

            with open(cache_path, 'w') as f:
                json.dump(token_ids, f)
            print(f"  Cached to {cache_path}")

        datasets[split] = CodeDataset(token_ids, chunk_size)
        print(f"  {split}: {len(datasets[split]):,} chunks of {chunk_size} tokens")

    return datasets['train'], datasets['validation']


def make_dataloaders(train_ds: Dataset, val_ds: Dataset, cfg: dict):
    """Create DataLoader objects with optimal settings for M-series Macs."""
    bs = cfg['training']['batch_size']
    nw = cfg['data']['num_workers']

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=nw, pin_memory=True, persistent_workers=(nw > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=True, persistent_workers=(nw > 0),
        drop_last=False,
    )
    return train_loader, val_loader
