"""
Entry point for Mini-CodeGPT training.

Usage:
  python train.py                          # train from scratch
  python train.py --resume checkpoints/checkpoint_epoch5.pt
  python train.py --config configs/gpt_small.yaml

Steps:
  1. Load config
  2. Train BPE tokenizer on the code corpus (or load cached)
  3. Build dataset and dataloaders
  4. Build model
  5. Train
"""

import argparse
import yaml
import torch
from pathlib import Path

from tokenizer.bpe import BPETokenizer
from models.gpt import MiniCodeGPT
from data.dataset import load_codesearchnet, build_corpus, prepare_datasets, make_dataloaders
from training.trainer import Trainer


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/gpt_small.yaml')
    parser.add_argument('--resume', default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--output_dir', default='checkpoints')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    print(f"Device: {device}")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tok_path = cfg['tokenizer']['save_path']
    if Path(tok_path).exists():
        tokenizer = BPETokenizer.load(tok_path)
    else:
        print("\nTraining BPE tokenizer...")
        # Use a smaller subset for tokenizer training — 10K samples is plenty
        # for learning a good vocab; using all 80K just makes the pure-Python
        # BPE loop 8x slower with negligible quality gain.
        tok_train_samples = cfg['tokenizer'].get('train_samples', 10000)
        texts = load_codesearchnet(
            'train', cfg['data']['language'], tok_train_samples
        )
        corpus = build_corpus(texts)
        tokenizer = BPETokenizer()
        tokenizer.train(corpus, vocab_size=cfg['tokenizer']['vocab_size'])
        tokenizer.save(tok_path)

    # Update config vocab_size from trained tokenizer
    cfg['model']['vocab_size'] = tokenizer.vocab_size

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\nPreparing datasets...")
    train_ds, val_ds = prepare_datasets(cfg, tokenizer)
    train_loader, val_loader = make_dataloaders(train_ds, val_ds, cfg)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    m = cfg['model']
    model = MiniCodeGPT(
        vocab_size=m['vocab_size'],
        context_len=m['context_len'],
        embed_dim=m['embed_dim'],
        num_heads=m['num_heads'],
        num_layers=m['num_layers'],
        mlp_ratio=m['mlp_ratio'],
        dropout=m['dropout'],
        bias=m['bias'],
    ).to(device)

    n_params = model.num_parameters()
    print(f"\nModel parameters: {n_params:,} ({n_params/1e6:.1f}M)")

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = Trainer(model, train_loader, val_loader, cfg, device,
                      tokenizer, output_dir=args.output_dir)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.fit()


if __name__ == '__main__':
    main()
