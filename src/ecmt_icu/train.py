"""Fit the model on one training partition. No held-out data are passed here."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import MultitaskBCE, SharedPrivateFTTransformer

LOG = logging.getLogger("icu")


def class_weights(y):
    """Eq. 22, calculated separately for each observed training label."""
    positives, negatives = (y == 1).sum(0), (y == 0).sum(0)
    if np.any(positives == 0) or np.any(negatives == 0):
        raise ValueError("Both classes must be observed for each task in a training fold.")
    return negatives / positives


def train_model(x, y, features, cardinalities, graphs, a, device, out):
    weights = class_weights(y)
    model = SharedPrivateFTTransformer(features, cardinalities, graphs, a).to(device)
    if model.fallback_tasks:
        LOG.warning(
            "ECMT-ICU %s uniform context fallback: %s",
            "inner" if out is None else "outer",
            model.fallback_tasks,
        )
    objective = MultitaskBCE(torch.as_tensor(weights, dtype=torch.float32), a.lambda_graph).to(
        device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=a.learning_rate, weight_decay=a.weight_decay
    )
    loader = DataLoader(
        TensorDataset(
            torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
        ),
        batch_size=a.batch_size,
        shuffle=True,
    )
    history = []
    for epoch in range(1, a.epochs + 1):
        model.train()
        totals = np.zeros(3)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, penalty = model(xb, return_graph_loss=True)
            loss = objective(logits, yb, penalty, mask=torch.isfinite(yb))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite objective. Check the inputs and optimizer.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            overall, graph = loss.item(), penalty.item()
            totals += len(xb) * np.array([overall, overall - a.lambda_graph * graph, graph])
        total, mt, graph = totals / len(x)
        history.append(
            dict(
                epoch=epoch,
                loss=total,
                multitask_bce=mt,
                graph_loss=graph,
                weighted_graph_loss=a.lambda_graph * graph,
            )
        )
        if out is not None and (epoch == 1 or epoch % 10 == 0 or epoch == a.epochs):
            LOG.info("%s epoch %d/%d loss %.5f", out.name, epoch, a.epochs, total)
    if out is None:
        return model
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    pd.DataFrame(
        model.context_weights.cpu().numpy(), index=a.outcome_columns, columns=features
    ).to_csv(out / "graph_context_weights.csv")
    pd.DataFrame(
        model.pair_support.cpu().numpy().astype(int), index=features, columns=features
    ).to_csv(out / "graph_pair_support.csv")
    torch.save(
        {
            "architecture": "ecmt_v1",
            "model": model.state_dict(),
            "objective": objective.state_dict(),
            "positive_weights": weights.tolist(),
            "features": list(features),
            "cardinalities": cardinalities,
            "config": json.loads(json.dumps(vars(a), default=str)),
            "uniform_fallback_tasks": getattr(model, "fallback_tasks", []),
        },
        out / "model.pt",
    )
    return model


@torch.no_grad()
def predict_logits(model, x, device, batch_size=256):
    model.eval()
    return np.concatenate(
        [
            model(
                torch.as_tensor(x[start : start + batch_size], dtype=torch.float32, device=device)
            )
            .cpu()
            .numpy()
            for start in range(0, len(x), batch_size)
        ],
        axis=0,
    )
