"""Shapley attributions for the total, shared and gated private logits."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import seaborn as sns

from .plotting import plt, save_figure
from .train import predict_components
from .utils import slug

LOG = logging.getLogger("icu")


def permutation_shap(predict, background, samples, permutations, seed):
    """Monte Carlo marginal SHAP with training-row backgrounds and random orders.

    For each permutation, a path goes from one background row to the explained
    row. Consecutive prediction differences are allocated to the introduced
    feature. All nine output channels use identical paths, so total SHAP equals
    shared SHAP plus private SHAP, up to floating-point error.
    """
    rng = np.random.default_rng(seed)
    n, d = samples.shape
    values = np.zeros((n, d, 9))
    expected = np.zeros((n, 9))
    for i, sample in enumerate(samples):
        for _ in range(permutations):
            order = rng.permutation(d)
            state = background[rng.integers(len(background))].copy()
            path = [state.copy()]
            for j in order:
                state[j] = sample[j]
                path.append(state.copy())
            predictions = predict(np.asarray(path))
            values[i, order] += np.diff(predictions, axis=0) / permutations
            expected[i] += predictions[0] / permutations
    return values, expected


def explain_fold(model, train_x, test_x, rows, features, a, device, fold, out):
    rng = np.random.default_rng(a.seed + fold)
    selected = rng.choice(len(test_x), min(a.shap_samples, len(test_x)), replace=False)
    bg = train_x[rng.choice(len(train_x), min(a.shap_background, len(train_x)), replace=False)]
    samples = test_x[selected]
    predict = lambda z: predict_components(model, np.asarray(z, dtype=np.float32), device)
    method = a.shap_method
    if method == "kernel":
        try:
            import shap

            explainer = shap.KernelExplainer(predict, bg)
            raw = explainer.shap_values(
                samples,
                nsamples=max(a.shap_nsamples, 2 * len(features) + 2),
                l1_reg=0.0,
                silent=True,
            )
            values = np.stack(raw, axis=-1) if isinstance(raw, list) else np.asarray(raw)
            if values.shape != (len(samples), len(features), 9):
                raise ValueError(f"Unexpected SHAP shape {values.shape}")
            expected = np.broadcast_to(np.asarray(explainer.expected_value), (len(samples), 9))
        except Exception as exc:
            LOG.warning("KernelSHAP failed (%s); using permutation Shapley estimator.", exc)
            method = "permutation"
    if method == "permutation":
        values, expected = permutation_shap(
            predict, bg, samples, a.shap_permutations, a.seed + fold
        )
    np.savez_compressed(
        out / "shap_values.npz",
        values=values,
        expected=expected,
        feature_values=samples,
        row_ids=rows[selected],
        feature_names=np.array(features),
        method=method,
        output_order=np.array(
            [f"{c}:{t}" for c in ["total", "shared", "private"] for t in a.outcome_columns]
        ),
    )
    residual = np.max(np.abs(values.sum(1) + expected - predict(samples)))
    LOG.info("Fold %d SHAP local-accuracy max residual %.3g", fold, residual)
    return values, samples


def beeswarm(values, feature_values, features, title, path, seed):
    try:
        import shap
    except ImportError:
        shap = None
    if shap is not None:
        plt.figure()
        shap.summary_plot(
            values,
            feature_values,
            feature_names=features,
            max_display=20,
            show=False,
            plot_type="dot",
        )
        plt.title(title + " (logits)")
        save_figure(path)
        return
    # Dependency-free Shapley dot summary when the optional SHAP package is absent.
    importance = np.abs(values).mean(0)
    order = np.argsort(importance)[-min(20, len(features)) :]
    rng = np.random.default_rng(seed)
    plt.figure(figsize=(9, max(4, len(order) * 0.32)))
    for row, j in enumerate(order):
        color = feature_values[:, j].astype(float)
        span = np.ptp(color)
        # Color normalization is for plotting only; model inputs are unchanged.
        color = (color - color.min()) / span if span else np.full_like(color, 0.5)
        plt.scatter(
            values[:, j],
            row + rng.uniform(-0.23, 0.23, len(values)),
            c=color,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            s=16,
            alpha=0.7,
        )
    plt.yticks(range(len(order)), [features[j] for j in order])
    plt.axvline(0, color="gray", lw=0.8)
    plt.xlabel("Marginal SHAP value (logit contribution)")
    plt.title(title + "\nColor: low to high feature value; category codes are arbitrary")
    save_figure(path)


def plot_importance(all_values, all_x, features, tasks, out, seed):
    values, x = np.concatenate(all_values), np.concatenate(all_x)
    rows = []
    for t, task in enumerate(tasks):
        for c, component in enumerate(["total", "shared", "private"]):
            importance = np.abs(values[:, :, c * 3 + t]).mean(0)
            for feature, value in zip(features, importance):
                rows.append(
                    {
                        "task": task,
                        "component": component,
                        "feature": feature,
                        "mean_abs_shap": value,
                    }
                )
            beeswarm(
                values[:, :, c * 3 + t],
                x,
                features,
                f"{task}: {component}",
                out / f"{slug(task)}_{component}_shap_beeswarm",
                seed,
            )
        total = np.abs(values[:, :, t]).mean(0)
        order = np.argsort(total)[-min(20, len(features)) :]
        plt.figure(figsize=(8, max(4, len(order) * 0.3)))
        plt.barh([features[j] for j in order], total[order], color="#417c9e")
        plt.xlabel("Mean absolute SHAP (logit)")
        plt.title(f"{task}: task-specific predictive importance")
        save_figure(out / f"{slug(task)}_feature_importance")
    table = pd.DataFrame(rows)
    table.to_csv(out / "feature_importance_summary.csv", index=False)
    heat = table.assign(channel=lambda d: d.task + ":" + d.component).pivot(
        index="feature", columns="channel", values="mean_abs_shap"
    )
    order = heat.sum(axis=1).sort_values(ascending=False).index
    # All features remain in the CSV; this is a display limit, not feature selection.
    plt.figure(figsize=(13, max(5, min(40, len(order)) * 0.32)))
    sns.heatmap(
        heat.loc[order[:40]], cmap="mako", linewidths=0.3, cbar_kws={"label": "Mean |SHAP| (logit)"}
    )
    plt.title("Shared and private pathway importance across held-out folds")
    save_figure(out / "shared_vs_private_importance")
    # Shared pathway attribution and overlap across tasks are different concepts.
    task_imp = table[table.component == "total"].pivot(
        index="feature", columns="task", values="mean_abs_shap"
    )
    normalized = task_imp.div(task_imp.sum(axis=0).replace(0, np.nan), axis=1).fillna(0)
    overlap = normalized.copy()
    overlap["common_overlap_min"] = normalized.min(axis=1)
    overlap["task_specific_spread"] = normalized.max(axis=1) - normalized.min(axis=1)
    overlap.to_csv(out / "cross_task_importance_overlap.csv")
