"""
Token sampling strategies for autoregressive generation.

Three knobs:
  temperature — divides the logits before softmax.
                1.0 = raw distribution, <1 = sharper/greedier, >1 = flatter/more random
  top_k       — zero out all but the k highest-probability tokens.
  top_p       — nucleus sampling: keep the smallest set of tokens whose cumulative
                probability exceeds p, zero out the rest.
"""

import torch
import torch.nn.functional as F


def sample_token(logits: torch.Tensor, temperature: float = 1.0,
                 top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """
    Sample one token from logits (1, vocab_size).
    Returns a (1, 1) int tensor.
    """
    logits = logits.float()

    # Temperature scaling
    if temperature != 1.0:
        logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_val = torch.topk(logits, top_k).values[:, -1, None]  # (1, 1)
        logits = logits.masked_fill(logits < kth_val, float('-inf'))

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cumprob = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens once cumulative prob exceeds p (shift right by 1 to keep at least 1)
        remove = (cumprob - F.softmax(sorted_logits, dim=-1)) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        # Scatter back to original order
        logits = torch.zeros_like(logits).scatter_(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)  # (1, 1)


def greedy_decode(logits: torch.Tensor) -> torch.Tensor:
    """Return the argmax token. logits: (1, vocab_size) -> (1, 1)."""
    return logits.argmax(dim=-1, keepdim=True)
