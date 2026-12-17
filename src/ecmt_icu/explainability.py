"""Full-OOF logit SHAP and shared/private latent representation sensitivity."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import seaborn as sns
import torch

from .plotting import plt, save_figure
from .train import predict_components
from .utils import slug

LOG = logging.getLogger("icu")


def representation_sensitivity(model, samples, background, features, tasks, device, fold, out):
    """Replace one feature at a time with training-background values.

    Measure mean per-patient RMS change in the shared latent and each private
    latent, before their output heads. Average over every sampled background
    donor. Divide by each pathway's training-background RMS spread for a
    dimensionless comparison. These are representation perturbation responses,
    not SHAP values, directional effects, or identified causal effects.
    """
    pathways = ["shared"] + [f"private:{task}" for task in tasks]
    modules = [model.shared_projection] + list(model.private_blocks)
    captured, handles = {}, []

    def capture(name):
        def hook(module, inputs, output):
            captured[name] = output.detach().cpu().numpy()
        return hook

    def representations(data):
        chunks = []
        with torch.no_grad():
            for start in range(0, len(data), 256):
                captured.clear()
                model(torch.as_tensor(data[start:start + 256], dtype=torch.float32, device=device))
                chunks.append(np.stack([captured[name] for name in pathways], axis=1))
        return np.concatenate(chunks)

    model.eval()
    try:
        for name, module in zip(pathways, modules):
            handles.append(module.register_forward_hook(capture(name)))
        baseline = representations(samples)
        reference = representations(background)
        spread = np.sqrt(np.mean((reference - reference.mean(axis=0)) ** 2, axis=(0, 2)))
        n_background = len(background)
        baseline = np.repeat(baseline, n_background, axis=0)
        rows = []
        for j, feature in enumerate(features):
            perturbed = np.repeat(samples, n_background, axis=0)
            perturbed[:, j] = np.tile(background[:, j], len(samples))
            change = np.sqrt(np.mean((representations(perturbed) - baseline) ** 2, axis=2)).mean(axis=0)
            for k, pathway in enumerate(pathways):
                rows.append({
                    "fold": fold,
                    "feature": feature,
                    "pathway": pathway,
                    "mean_rms_change": float(change[k]),
                    "reference_rms_spread": float(spread[k]),
                    "relative_rms_change": float(change[k] / spread[k]) if spread[k] > 1e-7 else np.nan,
                })
    finally:
        for handle in handles:
            handle.remove()
    result = pd.DataFrame(rows)
    result.to_csv(out / "representation_sensitivity.csv", index=False)
    return result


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
    sensitivity = representation_sensitivity(
        model, samples, bg, features, a.outcome_columns, device, fold, out
    )
    return values, samples, sensitivity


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


def plot_representation_sensitivity(all_sensitivity, features, tasks, out):
    """Summarize fold-local perturbation responses; NaN means no reference spread."""
    folds = pd.concat(all_sensitivity, ignore_index=True)
    folds.to_csv(out / "representation_sensitivity_folds.csv", index=False)
    summary = (
        folds.groupby(["feature", "pathway"])
        .agg(
            mean_rms_change=("mean_rms_change", "mean"),
            relative_rms_change_mean=("relative_rms_change", "mean"),
            relative_rms_change_std=("relative_rms_change", "std"),
            valid_folds=("relative_rms_change", "count"),
        )
        .reset_index()
    )
    summary.to_csv(out / "representation_sensitivity_summary.csv", index=False)
    heat = summary.pivot(
        index="feature", columns="pathway", values="relative_rms_change_mean"
    ).reindex(index=features, columns=["shared"] + [f"private:{task}" for task in tasks])
    heat.to_csv(out / "representation_sensitivity_heatmap.csv")
    plt.figure(figsize=(11, max(5, len(features) * 0.36)))
    # A constant reference pathway has undefined relative sensitivity, shown gray.
    plt.gca().set_facecolor("#dddddd")
    sns.heatmap(
        heat, mask=heat.isna(), cmap="mako", vmin=0, annot=True, fmt=".2f",
        cbar_kws={"label": "Mean latent RMS change / training-reference RMS spread"},
    )
    plt.xlabel("Representation pathway")
    plt.ylabel("Predictor replaced with training-background values")
    plt.title("Representation-sensitivity analysis\nFull-OOF sample; gray = undefined reference spread")
    save_figure(out / "representation_sensitivity_heatmap")
