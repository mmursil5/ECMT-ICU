"""ECMT-ICU shared and graph-masked private pathways and multitask objective."""

from __future__ import annotations

import torch
from torch import nn

from .feature_transformer import FeatureTokenizer, ResidualBlock, transformer


class SharedPrivateFTTransformer(nn.Module):
    """Global attention + three graph-masked private encoders; additive logit fusion.

    Private attention reads parent tokens only (plus self). Each graph has its own
    learnable outcome-query token; no true outcome values are ever model inputs.
    Graph masks apply before global feature mixing in the private pathways.
    The shared pathway remains unrestricted; priors constrain private interactions,
    not every possible dependence of the combined prediction.
    """

    def __init__(self, features, cardinalities, graphs, a):
        super().__init__()
        dim = a.embedding_dim
        self.tokenizer = FeatureTokenizer(len(features), cardinalities, dim)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.queries = nn.Parameter(torch.randn(3, 1, dim) * 0.02)
        self.shared_encoder = transformer(dim, a.num_heads, a.transformer_layers, a.dropout)
        self.shared_projection = ResidualBlock(dim, a.dropout)
        self.private_encoders = nn.ModuleList(
            [transformer(dim, a.num_heads, a.private_layers, a.dropout) for _ in range(3)]
        )
        self.private_blocks = nn.ModuleList([ResidualBlock(dim, a.dropout) for _ in range(3)])
        self.shared_heads = nn.ModuleList([nn.Linear(dim, 1) for _ in range(3)])
        self.private_heads = nn.ModuleList([nn.Linear(dim, 1, bias=False) for _ in range(3)])
        self.gates = nn.Parameter(torch.zeros(3))
        for t, graph in enumerate(graphs):
            names = list(features) + [a.outcome_columns[t]]
            mask = torch.ones(len(names), len(names), dtype=torch.bool)
            mask.fill_diagonal_(False)
            lookup = {name: j for j, name in enumerate(names)}
            for parent, child in graph.edges:
                mask[lookup[child], lookup[parent]] = False
            self.register_buffer(f"mask_{t}", mask)

    def forward(self, x, components=False):
        tokens = self.tokenizer(x)
        cls = self.cls.expand(x.shape[0], -1, -1)
        shared = self.shared_projection(self.shared_encoder(torch.cat([cls, tokens], 1))[:, 0])
        shared_logits, private_logits = [], []
        for t in range(3):
            query = self.queries[t : t + 1].expand(x.shape[0], -1, -1)
            private = self.private_encoders[t](
                torch.cat([tokens, query], 1), mask=getattr(self, f"mask_{t}")
            )[:, -1]
            private = self.private_blocks[t](private)
            shared_logits.append(self.shared_heads[t](shared).squeeze(-1))
            private_logits.append(
                torch.sigmoid(self.gates[t]) * self.private_heads[t](private).squeeze(-1)
            )
        s, p = torch.stack(shared_logits, 1), torch.stack(private_logits, 1)
        return (s + p, s, p) if components else s + p


class MultitaskBCE(nn.Module):
    def __init__(self, positive_weights, uncertainty=False):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=positive_weights, reduction="none")
        self.uncertainty = uncertainty
        self.log_variances = nn.Parameter(torch.zeros(3), requires_grad=uncertainty)

    def forward(self, logits, targets):
        # Positive weights derive only from the training fold. Task-wise BCE is
        # averaged across rows, then combined; no focal loss or resampling occurs.
        losses = self.bce(logits, targets).mean(0)
        if self.uncertainty:
            s = self.log_variances.clamp(-5, 5)
            return (torch.exp(-s) * losses + s).mean()
        return losses.mean()
