"""
Interactive code generation with a trained MiniCodeGPT checkpoint.

Usage:
  python generate.py --checkpoint checkpoints/checkpoint_epoch20_best.pt
  python generate.py --checkpoint checkpoints/checkpoint_epoch20_best.pt \
      --prompt "def binary_search(arr, target):" \
      --max_tokens 200 --temperature 0.8 --top_k 50
"""

import argparse
import torch
from pathlib import Path

from tokenizer.bpe import BPETokenizer
from models.gpt import MiniCodeGPT


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_from_checkpoint(ckpt_path: str, tokenizer: BPETokenizer,
                                device: torch.device) -> MiniCodeGPT:
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt['model_state']

    # Infer architecture from checkpoint weights
    tok_embed = state['tok_embed.weight']
    vocab_size, embed_dim = tok_embed.shape
    context_len = state['pos_embed.weight'].shape[0]
    num_layers = sum(1 for k in state if k.startswith('blocks.') and k.endswith('.ln1.weight'))

    # Count heads from qkv weight shape: (3*embed_dim, embed_dim)
    # We can't directly infer num_heads from weights alone, so use a heuristic:
    # assume head_dim = 64 (GPT-2 convention) or embed_dim/6
    head_dim = 64 if embed_dim % 64 == 0 else embed_dim // 6
    num_heads = embed_dim // head_dim

    model = MiniCodeGPT(
        vocab_size=vocab_size,
        context_len=context_len,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded model: {model.num_parameters()/1e6:.1f}M params from {ckpt_path}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--tokenizer', default='tokenizer/tokenizer.json')
    parser.add_argument('--prompt', default='def ')
    parser.add_argument('--max_tokens', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--top_p', type=float, default=0.95)
    parser.add_argument('--num_samples', type=int, default=1)
    args = parser.parse_args()

    device = get_device()
    tokenizer = BPETokenizer.load(args.tokenizer)
    model = load_model_from_checkpoint(args.checkpoint, tokenizer, device)

    print(f"\nPrompt: {repr(args.prompt)}")
    print("=" * 60)

    for i in range(args.num_samples):
        ids = tokenizer.encode(args.prompt, add_special_tokens=False)
        idx = torch.tensor([ids], dtype=torch.long, device=device)

        out = model.generate(
            idx,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            eos_id=tokenizer.eos_id,
        )
        text = tokenizer.decode(out[0].tolist())

        if args.num_samples > 1:
            print(f"\n--- Sample {i+1} ---")
        print(text)
        print("=" * 60)


if __name__ == '__main__':
    main()
