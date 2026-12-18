"""Tabular feature tokens, Transformer encoder and residual projection."""

from __future__ import annotations

import torch
from torch import nn


class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, cardinalities, dim):
        super().__init__()
        self.embeddings = nn.ModuleDict(
            {str(j): nn.Embedding(k, dim) for j, k in cardinalities.items()}
        )
        self.weight = nn.Parameter(torch.randn(n_features, dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, dim))

    def forward(self, x):
        return torch.stack(
            [
                self.embeddings[str(j)](x[:, j].long())
                if str(j) in self.embeddings
                else x[:, j, None] * self.weight[j] + self.bias[j]
                for j in range(x.shape[1])
            ],
            dim=1,
        )


class EncoderBlock(nn.Module):
    """Pre-LN attention and feed-forward residuals (Eqs. 4–7)."""

    def __init__(self, dim, heads, hidden, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # Dropout follows MHA, never the softmax probabilities in the penalty.
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.0)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, need_weights):
        u = self.norm1(x)
        update, attention = self.attention(
            u, u, u, need_weights=need_weights, average_attn_weights=False
        )
        x = x + self.dropout(update)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x, attention


class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return x + self.net(x)
