"""Five-fold joint stratification and secondary balanced-subset selection."""

from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import StratifiedKFold

LOG = logging.getLogger("icu")


def multitask_folds(y, seed):
    """Stratify joint labels if feasible; otherwise greedily balance rare joint labels."""
    joint = y @ np.array([4, 2, 1])
    _, counts = np.unique(joint, return_counts=True)
    if counts.min() >= 5:
        yield from StratifiedKFold(5, shuffle=True, random_state=seed).split(y, joint)
        return
    LOG.warning("Rare joint labels: using joint-pattern round-robin allocation.")
    rng = np.random.default_rng(seed)
    bins = [[] for _ in range(5)]
    for label in sorted(np.unique(joint), key=lambda k: np.sum(joint == k)):
        rows = rng.permutation(np.flatnonzero(joint == label))
        # Each block contributes at most one row per fold, including rare patterns.
        for start in range(0, len(rows), 5):
            order = np.argsort(np.array([len(b) for b in bins]) + rng.random(5) * 0.01)
            for f, row in zip(order, rows[start : start + 5]):
                bins[f].append(int(row))
    for rows in bins:
        test = np.array(sorted(rows), dtype=int)
        train = np.setdiff1d(np.arange(len(y)), test)
        yield train, test


def balance_test(y, seed):
    """Eight integer pattern counts maximize retained n subject to three zero margins.

    If exact simultaneous balance has no nonempty solution, minimize absolute
    imbalance while retaining at least half the fold; never duplicate rows or
    relabel patients. Solver failure falls back to the complete held-out fold.
    MILP has only eight decision variables, independent of the number of patients.
    """
    patterns = (np.arange(8)[:, None] >> np.array([2, 1, 0])) & 1
    labels = y @ np.array([4, 2, 1])
    counts = np.bincount(labels, minlength=8)
    result = milp(
        -np.ones(8),
        integrality=np.ones(8),
        bounds=Bounds(np.zeros(8), counts),
        constraints=LinearConstraint((2 * patterns - 1).T, np.zeros(3), np.zeros(3)),
        options={"time_limit": 30.0},
    )
    if result.x is not None:
        keep = np.rint(result.x).astype(int)
        valid = (
            (keep >= 0).all()
            and (keep <= counts).all()
            and np.all((2 * patterns - 1).T @ keep == 0)
        )
        if valid and keep.sum() >= 2:
            rng = np.random.default_rng(seed)
            rows = np.sort(
                np.concatenate(
                    [rng.permutation(np.flatnonzero(labels == k))[: keep[k]] for k in range(8)]
                )
            )
            return rows, "exact_maximum" if result.success else "exact_feasible"
    # Best effort: retain at least half the fold, minimize the sum of the
    # three absolute class-count differences, then maximize retained rows.
    # This explicit size floor prevents a misleading one- or two-row solution.
    minimum_n = max(2, int(np.ceil(len(y) / 2)))
    margins = (2 * patterns - 1).T.astype(float)
    matrix = np.vstack(
        [
            np.column_stack([margins, -np.eye(3)]),
            np.column_stack([-margins, -np.eye(3)]),
            np.r_[np.ones(8), np.zeros(3)][None, :],
        ]
    )
    lower = np.r_[np.full(6, -np.inf), minimum_n]
    upper = np.r_[np.zeros(6), np.inf]
    bounds = Bounds(np.zeros(11), np.r_[counts, np.full(3, len(y))])
    near = milp(
        np.r_[np.zeros(8), np.ones(3)],
        integrality=np.ones(11),
        bounds=bounds,
        constraints=LinearConstraint(matrix, lower, upper),
        options={"time_limit": 30.0},
    )
    if near.x is not None:
        optimum = np.rint(near.x[8:]).sum()
        refined = milp(
            np.r_[-np.ones(8), np.zeros(3)],
            integrality=np.ones(11),
            bounds=bounds,
            constraints=LinearConstraint(
                np.vstack([matrix, np.r_[np.zeros(8), np.ones(3)]]),
                np.r_[lower, -np.inf],
                np.r_[upper, optimum],
            ),
            options={"time_limit": 30.0},
        )
        candidate = refined.x if refined.x is not None else near.x
        keep = np.rint(candidate[:8]).astype(int)
        if (keep >= 0).all() and (keep <= counts).all() and keep.sum() >= minimum_n:
            rng = np.random.default_rng(seed)
            rows = np.sort(
                np.concatenate(
                    [rng.permutation(np.flatnonzero(labels == k))[: keep[k]] for k in range(8)]
                )
            )
            LOG.warning(
                "Exact balance unavailable; selected best-effort subset of %d rows.", len(rows)
            )
            return rows, "approximate_minimum_absolute_imbalance_half_fold_floor"
    LOG.warning("Balancing optimization failed; retaining complete held-out fold.")
    return np.arange(len(y)), "solver_failure_full_fold"
