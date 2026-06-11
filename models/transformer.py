"""
Transformer building blocks for a decoder-only (GPT-style) language model.

Key design decisions:
  - Causal (masked) self-attention: each token attends only to past tokens.
  - Pre-norm: LayerNorm before attention and MLP (more stable than post-norm).
  - No cross-attention: this is a pure language model, not seq2seq.
  - Bias terms are configurable (GPT-2 uses bias, GPT-3 does not).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal mask.

    For a sequence of length T, token i can only attend to tokens 0..i.
    This is enforced by adding -inf to the upper triangle of the attention
    score matrix before softmax, making those entries zero after softmax.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float, bias: bool, context_len: int):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Project input to Q, K, V all at once (3 * embed_dim output)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        # Causal mask: lower-triangular matrix of 1s, registered as a buffer
        # so it moves to the right device automatically with .to(device)
        mask = torch.tril(torch.ones(context_len, context_len))
        self.register_buffer('causal_mask', mask.view(1, 1, context_len, context_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, embed_dim

        # Compute Q, K, V and split heads
        qkv = self.qkv(x)                          # (B, T, 3*C)
        q, k, v = qkv.split(C, dim=-1)             # each: (B, T, C)

        # Reshape to (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, T, T)

        # Apply causal mask: set future positions to -inf
        attn = attn.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # Aggregate values
        out = attn @ v                              # (B, H, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        return self.resid_drop(self.proj(out))


class MLP(nn.Module):
    """Feed-forward network: two linear layers with GELU activation."""

    def __init__(self, embed_dim: int, mlp_ratio: int, dropout: float, bias: bool):
        super().__init__()
        hidden = embed_dim * mlp_ratio
        self.fc1 = nn.Linear(embed_dim, hidden, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, embed_dim, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """
    One decoder block: pre-norm → attention → residual, pre-norm → MLP → residual.
    Pre-norm (LN before the sublayer) is more stable than post-norm.
    """

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: int,
                 dropout: float, bias: bool, context_len: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, dropout, bias, context_len)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
