"""Training and component-level prediction for one fold."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ecmt_icu import MultitaskBCE, SharedPrivateFTTransformer

LOG = logging.getLogger("icu")


def train_model(x, y, features, cardinalities, graphs, a, device, out):
    positives = y.sum(0)
    if np.any(positives == 0) or np.any(positives == len(y)):
        raise ValueError("A training fold lacks a class; reliable 5-fold training is infeasible.")
    weights = (
        np.array(a.pos_weight)
        if a.pos_weight is not None
        else np.ones(3)
        if a.no_class_weight
        else (len(y) - positives) / positives
    )
    model = SharedPrivateFTTransformer(features, cardinalities, graphs, a).to(device)
    objective = MultitaskBCE(
        torch.tensor(weights, dtype=torch.float32, device=device), a.uncertainty_weighting
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(objective.parameters()),
        lr=a.learning_rate,
        weight_decay=a.weight_decay,
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)),
        batch_size=a.batch_size,
        shuffle=True,
    )
    history = []
    # Fixed epoch budget: outer test data never chooses checkpoints or thresholds.
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(xb), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Nonfinite training loss; inspect inputs and learning rate."
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * len(xb)
        history.append({"epoch": epoch, "loss": total / len(x)})
        if epoch == 1 or epoch % 10 == 0 or epoch == a.epochs:
            LOG.info("%s epoch %d/%d loss %.5f", out.name, epoch, a.epochs, total / len(x))
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    torch.save(
        {
            "model": model.state_dict(),
            "objective": objective.state_dict(),
            "positive_weights": weights.tolist(),
            "features": list(features),
            "cardinalities": cardinalities,
            "config": vars(a),
        },
        out / "model.pt",
    )
    return model


def predict_components(model, x, device, batch_size=256):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32, device=device)
            outputs.append(torch.cat(model(xb, components=True), 1).cpu().numpy())
    return np.concatenate(outputs, 0)
