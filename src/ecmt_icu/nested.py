"""Fold-local estimator for GridSearchCV. Only the refit sees a whole development set."""

from __future__ import annotations

import json
from copy import copy

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV

from .clinical_graph import graph_from_training
from .train import class_weights, predict_logits, train_model
from .utils import seed_all


class FoldEstimator(BaseEstimator):
    def __init__(self, config, constraints, categorical, device, learning_rate=0.001):
        self.config = config
        self.constraints = constraints
        self.categorical = categorical
        self.device = device
        self.learning_rate = learning_rate

    def encode(self, x):
        if tuple(x.columns) != self.names_:
            raise ValueError("Column names or order differ from training.")
        values = np.empty(x.shape, dtype=np.float32)
        for j, f in enumerate(self.names_):
            if j in self.maps_:
                values[:, j] = x[f].map(self.maps_[j]).fillna(0).to_numpy()
            else:
                values[:, j] = x[f].to_numpy(dtype=np.float32)
        return values

    def fit(self, X, y, *, out=None):
        a = copy(self.config)
        a.learning_rate = self.learning_rate
        class_weights(y)
        seed_all(a.seed)
        self.names_ = tuple(X.columns)
        categorical = set(self.categorical)
        if a.categorical_columns is None:
            categorical.update(
                j for j, col in enumerate(self.names_) if set(X[col].unique()) <= {0, 1}
            )
        self.maps_ = {
            j: {v: k + 1 for k, v in enumerate(pd.unique(X.iloc[:, j]))}
            for j in sorted(categorical)
        }
        self.cards_ = {j: len(v) + 1 for j, v in self.maps_.items()}
        train = self.encode(X)
        if out is not None:
            levels = {self.names_[j]: list(m) for j, m in self.maps_.items()}
            (out / "category_vocabularies.json").write_text(
                json.dumps(levels, default=str, indent=2)
            )
        self.graphs_ = [
            graph_from_training(train, y[:, t], list(X.columns), name, a, self.constraints, out)
            for t, name in enumerate(a.outcome_columns)
        ]
        self.model_ = train_model(
            train, y, list(X.columns), self.cards_, self.graphs_, a, self.device, out
        )
        return self

    def predict(self, X):
        encoded = self.encode(X)
        logits = predict_logits(self.model_, encoded, self.device)
        return torch.from_numpy(logits).sigmoid().numpy()

    def score(self, X, y):
        scores = []
        p = self.predict(X)
        for j in range(3):
            keep = np.isfinite(y[:, j])
            if np.unique(y[keep, j]).size == 2:
                scores.append(roc_auc_score(y[keep, j], p[keep, j]))
        if not scores:
            raise ValueError("No task has both classes on the inner validation split.")
        return float(np.mean(scores))


def select_and_refit(x, y, inner, a, categorical, constraints, device, out):
    rates = a.learning_rates
    estimator = FoldEstimator(a, constraints, categorical, device)
    search = GridSearchCV(
        estimator,
        {"learning_rate": rates},
        cv=inner,
        refit=False,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(x, y)
    pd.DataFrame(search.cv_results_).to_csv(out / "inner_search.csv", index=False)
    (out / "selection.json").write_text(
        json.dumps(
            dict(
                seed=a.seed,
                parameters=search.best_params_,
                mean_inner_auroc=search.best_score_,
            ),
            indent=2,
        )
    )
    return estimator.set_params(**search.best_params_).fit(x, y, out=out)
