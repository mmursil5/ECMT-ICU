"""Shared FT-Transformer, graph-derived contexts and soft attention regularization."""

from __future__ import annotations

import networkx as nx
import torch
from torch import nn

from .feature_transformer import EncoderBlock, FeatureTokenizer, ResidualBlock


def graph_priors(features, outcomes, graphs, empty_policy="error"):
    """Return fixed task weights [3,d], union support [d,d] and any fallback tasks.

    Relevance is inverse directed distance to the outcome. Support for the
    regularizer uses direct predictor pairs in either orientation, across DAGs.
    These conventions resolve unspecified details in Eqs. 12 and 25.
    """
    features, outcomes = list(features), list(outcomes)
    index = {name: i for i, name in enumerate(features)}
    n = len(index)
    if not n or n != len(features) or set(features) & set(outcomes):
        raise ValueError("Predictors must be unique, nonempty and exclude outcomes.")
    if len(graphs) != 3 or len(outcomes) != 3 or len(set(outcomes)) != 3:
        raise ValueError("Supply one training DAG for each of three distinct outcomes.")
    if empty_policy not in {"error", "uniform"}:
        raise ValueError("Unknown empty-graph policy.")
    raw = torch.zeros(3, n)
    support = torch.zeros(n, n, dtype=torch.bool)
    fallback = []
    for t, (name, graph) in enumerate(zip(outcomes, graphs)):
        if set(graph) != set(features) | {name} or not nx.is_directed_acyclic_graph(graph):
            raise ValueError(f"Expected a DAG on all predictors and {name} only.")
        distance = nx.single_source_shortest_path_length(graph.reverse(copy=False), name)
        for f, j in index.items():
            if f in distance:
                raw[t, j] = 1.0 / distance[f]
        if not raw[t].any():
            if empty_policy == "error":
                raise ValueError(
                    f"No ancestors for {name}. Review the training DAG or "
                    "explicitly opt into --empty_graph_policy uniform."
                )
            fallback.append(name)
            raw[t].fill_(1.0)
        for u, v in graph.edges:
            if u in index and v in index:
                i, j = index[u], index[v]
                support[i, j] = support[j, i] = True
    return raw / raw.sum(1, keepdim=True), support, fallback


def attention_penalty(attention, unsupported):
    """Average unsupported mass per predictor query, patient and head."""
    # No row or column for CLS. The diagonal is exempt in unsupported.
    return (attention[:, :, 1:, 1:] * unsupported).sum(-1).mean()


class SharedPrivateFTTransformer(nn.Module):
    """Input [B,d]. Returns three logits, optionally the differentiable graph loss."""

    def __init__(self, features, cardinalities, graphs, a):
        super().__init__()
        d, h, p = a.embedding_dim, a.hidden_dim, a.dropout
        weights, support, self.fallback_tasks = graph_priors(
            features,
            a.outcome_columns,
            graphs,
            a.empty_graph_policy,
        )
        self.register_buffer("context_weights", weights)
        self.register_buffer("pair_support", support)
        self.tokenizer = FeatureTokenizer(len(features), cardinalities, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.shared_encoder = nn.ModuleList(
            EncoderBlock(d, a.num_heads, h, p) for _ in range(a.transformer_layers)
        )
        self.shared_projection = ResidualBlock(d, h, p)
        self.private_projections = nn.ModuleList(nn.Linear(d, d) for _ in range(3))
        self.private_blocks = nn.ModuleList(ResidualBlock(d, h, p) for _ in range(3))
        self.fusions = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d))
            for _ in range(3)
        )
        self.heads = nn.ModuleList(nn.Linear(d, 1) for _ in range(3))

    def forward(self, x, *, return_graph_loss=False):
        tokens = self.tokenizer(x)
        encoded = torch.cat((self.cls.expand(x.size(0), -1, -1), tokens), dim=1)
        penalties = []
        if return_graph_loss:
            unsupported = ~self.pair_support
            unsupported.fill_diagonal_(False)
        for block in self.shared_encoder:
            encoded, attention = block(encoded, need_weights=return_graph_loss)
            if return_graph_loss:
                penalties.append(attention_penalty(attention, unsupported))
        shared = self.shared_projection(encoded[:, 0])  # Eq. 11
        contexts = torch.einsum("td,bdk->btk", self.context_weights, encoded[:, 1:])  # Eqs. 12–13
        logits = []
        for t in range(3):
            u = self.private_projections[t](shared + contexts[:, t])  # Eq. 14
            private = self.private_blocks[t](u)  # Eqs. 15–16
            fused = self.fusions[t](torch.cat((shared, private), dim=-1))
            logits.append(self.heads[t](fused))  # Eqs. 17–18
        scores = torch.cat(logits, dim=1)
        if return_graph_loss:
            return scores, torch.stack(penalties).mean()
        return scores


class MultitaskBCE(nn.Module):
    """Equal task weights with a per-task observed-label denominator (Eqs. 22–25)."""

    def __init__(self, positive_weights, lambda_graph=0.05):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=positive_weights, reduction="none")
        self.lambda_graph = lambda_graph

    def classification_loss(self, logits, targets, mask=None):
        observed = ~torch.isnan(targets)
        if mask is not None:
            if mask.shape != targets.shape:
                raise ValueError("Outcome availability must have the same shape as labels.")
            observed = observed & mask.bool()
        # Avoid NaNs before computing BCE, including its backward pass.
        safe = targets.masked_fill(~observed, 0).to(logits.dtype)
        losses = self.bce(logits, safe).masked_fill(~observed, 0)
        counts = observed.sum(dim=0)
        per_task = losses.sum(dim=0) / counts.clamp_min(1)
        return per_task.sum() / (counts > 0).sum().clamp_min(1)

    def forward(self, logits, targets, graph_loss, mask=None):
        return self.classification_loss(logits, targets, mask) + self.lambda_graph * graph_loss
