"""Discrimination, classification and calibration for both evaluation populations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .plotting import plt, save_figure
from .utils import slug

METRICS = ["accuracy", "precision", "recall", "f1", "auroc", "brier"]


def metrics(y, probability):
    pred = probability >= 0.5
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        auroc=roc_auc_score(y, probability) if len(np.unique(y)) == 2 else np.nan,
        brier=brier_score_loss(y, probability),
    )


def calibration_statistics(y, p):
    edges = np.linspace(0, 1, 11)
    groups = np.minimum(np.digitize(p, edges[1:-1]), 9)
    ece = sum(
        np.mean(groups == b) * abs(y[groups == b].mean() - p[groups == b].mean())
        for b in range(10)
        if np.any(groups == b)
    )
    return {
        "n": len(y),
        "prevalence": y.mean(),
        "mean_probability": p.mean(),
        "calibration_in_the_large_difference": float(p.mean() - y.mean()),
        "ece_10_equal_width_bins": ece,
        "average_precision": average_precision_score(y, p) if y.sum() else np.nan,
    }


def plot_evaluation(predictions, tasks, out):
    calibration_rows = []
    for population in ["full_oof", "balanced_subset"]:
        data = (
            predictions if population == "full_oof" else predictions[predictions.balanced_selected]
        )
        for task in tasks:
            subset = data[data.task == task]
            y, p = subset.y_true.to_numpy(), subset.probability.to_numpy()
            base = out / f"{population}_{slug(task)}"
            calibration_rows.append(
                {"population": population, "task": task, **calibration_statistics(y, p)}
            )
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for fold, rows in subset.groupby("fold"):
                if rows.y_true.nunique() == 2:
                    fpr, tpr, _ = roc_curve(rows.y_true, rows.probability)
                    axes[0].plot(fpr, tpr, alpha=0.25, lw=1)
            if len(np.unique(y)) == 2:
                fpr, tpr, _ = roc_curve(y, p)
                axes[0].plot(fpr, tpr, lw=2, label=f"OOF AUROC={roc_auc_score(y, p):.3f}")
                axes[0].legend(fontsize=8)
            axes[0].plot([0, 1], [0, 1], "--", color="gray")
            axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
            precision, recall, _ = precision_recall_curve(y, p)
            axes[1].plot(recall, precision, lw=2)
            axes[1].axhline(y.mean(), ls="--", color="gray")
            axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
            observed, predicted = calibration_curve(y, p, n_bins=10, strategy="uniform")
            axes[2].plot(predicted, observed, "o-")
            axes[2].plot([0, 1], [0, 1], "--", color="gray")
            axes[2].set(
                xlabel="Mean predicted probability",
                ylabel="Observed fraction positive",
                title="Calibration",
                xlim=(0, 1),
                ylim=(0, 1),
            )
            fig.suptitle(f"{task} | {population} | n={len(y)}")
            save_figure(base.with_name(base.name + "_curves"))
            cm = confusion_matrix(y, p >= 0.5, labels=[0, 1])
            pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
                base.with_name(base.name + "_confusion.csv")
            )
            plt.figure(figsize=(4, 3.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
            plt.xlabel("Predicted class")
            plt.ylabel("True class")
            plt.title(task)
            save_figure(base.with_name(base.name + "_confusion"))
    pd.DataFrame(calibration_rows).to_csv(out / "calibration_statistics.csv", index=False)
