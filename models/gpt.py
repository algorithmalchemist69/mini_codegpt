"""
MiniCodeGPT — a small decoder-only transformer for Python code generation.

Architecture (GPT-2 style):
  token embedding + positional embedding
  → N × TransformerBlock (causal self-attention + MLP)
  → LayerNorm
  → linear head to vocab logits

Weight tying: the output projection reuses the token embedding matrix,
  reducing parameters and improving performance (Press & Wolf, 2017).
"""

import math
import torch
import torch.nn as nn
from .transformer import TransformerBlock


class MiniCodeGPT(nn.Module):
    def __init__(self, vocab_size: int, context_len: int, embed_dim: int,
                 num_heads: int, num_layers: int, mlp_ratio: int = 4,
                 dropout: float = 0.1, bias: bool = True):
        super().__init__()
        self.context_len = context_len

        self.tok_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(context_len, embed_dim)
        self.embed_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, bias, context_len)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)

        # Output head — weight-tied to token embedding
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.head.weight = self.tok_embed.weight  # weight tying

        self._init_weights()

    def _init_weights(self):
        """GPT-2 style init: N(0, 0.02), residual projections scaled by 1/sqrt(num_layers)."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Scale down residual projections so the residual stream doesn't blow up
        num_layers = len(self.blocks)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0,
                            std=0.02 / math.sqrt(2 * num_layers))
            nn.init.normal_(block.mlp.fc2.weight, mean=0.0,
                            std=0.02 / math.sqrt(2 * num_layers))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: (B, T) token IDs
        returns logits: (B, T, vocab_size)
        """
        B, T = idx.shape
        assert T <= self.context_len, f"Sequence length {T} exceeds context_len {self.context_len}"

        pos = torch.arange(T, device=idx.device)
        x = self.embed_drop(self.tok_embed(idx) + self.pos_embed(pos))

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        return self.head(x)  # (B, T, vocab_size)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                 eos_id: int = -1) -> torch.Tensor:
        """
        Autoregressively generate tokens.

        Args:
            idx: (1, T) seed token IDs
            max_new_tokens: how many tokens to generate
            temperature: >1 = more random, <1 = more deterministic
            top_k: keep only top-k logits (0 = disabled)
            top_p: nucleus sampling threshold (1.0 = disabled)
            eos_id: stop early if this token is generated (-1 = disabled)
        """
        from utils.sampling import sample_token

        self.eval()
        for _ in range(max_new_tokens):
            # Crop to context window
            idx_cond = idx[:, -self.context_len:]
            logits = self(idx_cond)          # (1, T, vocab_size)
            logits = logits[:, -1, :]        # last token: (1, vocab_size)

            next_id = sample_token(logits, temperature, top_k, top_p)
            idx = torch.cat([idx, next_id], dim=1)

            if eos_id >= 0 and next_id.item() == eos_id:
                break

        return idx

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
