# Mini-CodeGPT

A decoder-only Transformer (GPT-2 style) trained from scratch on Python code, built entirely in PyTorch. Trained on the CodeSearchNet Python dataset on Apple M4 Pro.

## Architecture

| Component | Value |
|-----------|-------|
| Layers | 6 |
| Attention heads | 6 |
| Embedding dim | 384 |
| Context length | 256 tokens |
| MLP ratio | 4× |
| Vocab size | ~8,000 (BPE) |
| Parameters | ~22M |

## What's built from scratch

- **BPE Tokenizer** — byte-level, GPT-2 split pattern, trained on the code corpus
- **Causal Self-Attention** — multi-head, causal mask, scaled dot-product
- **Transformer Blocks** — pre-norm, residual connections
- **Weight-tied output head** — embedding matrix reused for logits
- **Cosine LR schedule** with linear warmup
- **Top-k / Top-p (nucleus) sampling** for generation

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
# Train from scratch (~3-4 hours on M4 Pro)
python train.py

# Resume from checkpoint
python train.py --resume checkpoints/checkpoint_epoch10.pt
```

Training automatically:
1. Downloads CodeSearchNet Python (~80K functions)
2. Trains the BPE tokenizer (vocab_size=8000)
3. Tokenizes and caches the corpus
4. Trains the GPT model with TensorBoard logging
5. Generates code samples every epoch for qualitative monitoring

## Generation

```bash
python generate.py \
    --checkpoint checkpoints/checkpoint_epoch20_best.pt \
    --prompt "def binary_search(arr, target):" \
    --max_tokens 200 --temperature 0.8 --top_k 50
```

## Project structure

```
mini_codegpt/
├── configs/gpt_small.yaml      # Hyperparameters
├── tokenizer/bpe.py            # BPE tokenizer from scratch
├── models/
│   ├── transformer.py          # CausalSelfAttention, MLP, TransformerBlock
│   └── gpt.py                  # MiniCodeGPT (full model + generate())
├── data/dataset.py             # CodeSearchNet loading + CodeDataset
├── training/trainer.py         # Training loop, LR schedule, checkpointing
├── utils/sampling.py           # temperature / top-k / top-p sampling
├── train.py                    # Entry point
├── generate.py                 # Interactive generation
└── notebooks/generate.ipynb   # Notebook walkthrough
```

## Author

Sarvesh S — IIT Madras (ED23B042)
