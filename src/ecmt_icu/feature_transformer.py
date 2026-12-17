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


def transformer(dim, heads, layers, dropout):
    block = nn.TransformerEncoderLayer(
        dim, heads, dim * 4, dropout, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x):
        return x + self.net(x)
