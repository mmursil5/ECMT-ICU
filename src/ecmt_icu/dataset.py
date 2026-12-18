"""Five-fold joint stratification with partial label support."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.model_selection import StratifiedKFold

LOG = logging.getLogger("icu")


def multitask_folds(y, seed, k=5):
    """Stratify joint labels if feasible; otherwise greedily balance rare joint labels."""
    # Complete labels use Eq. 26. Partial patterns get disjoint ternary codes.
    partial = np.isnan(y).any(axis=1)
    joint = np.nan_to_num(y).astype(int) @ np.array([4, 2, 1])
    joint[partial] = 8 + np.nan_to_num(y[partial], nan=2).astype(int) @ [9, 3, 1]
    _, counts = np.unique(joint, return_counts=True)
    if counts.min() >= k:
        yield from StratifiedKFold(k, shuffle=True, random_state=seed).split(y, joint)
        return
    LOG.warning("Rare joint labels: using joint-pattern round-robin allocation.")
    rng = np.random.default_rng(seed)
    bins = [[] for _ in range(k)]
    for label in sorted(np.unique(joint), key=lambda label_id: np.sum(joint == label_id)):
        rows = rng.permutation(np.flatnonzero(joint == label))
        # Each block contributes at most one row per fold, including rare patterns.
        for start in range(0, len(rows), k):
            order = np.argsort(np.array([len(b) for b in bins]) + rng.random(k) * 0.01)
            for f, row in zip(order, rows[start : start + k]):
                bins[f].append(int(row))
    for rows in bins:
        test = np.array(sorted(rows), dtype=int)
        train = np.setdiff1d(np.arange(len(y)), test)
        yield train, test
