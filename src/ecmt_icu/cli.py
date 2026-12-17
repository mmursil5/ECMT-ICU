"""Run the five-fold ECMT-ICU research pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .clinical_graph import graph_from_training
from .config import arguments
from .data_loader import encode_fold, load_excel
from .dataset import multitask_folds
from .evaluation import METRICS, metrics, plot_evaluation
from .explainability import explain_fold, plot_importance, plot_representation_sensitivity
from .train import predict_components, train_model
from .utils import seed_all

LOG = logging.getLogger("icu")


def main():
    a = arguments()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
    )
    torch.set_num_threads(a.threads)
    seed_all(a.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    )
    (out / "config.json").write_text(json.dumps(vars(a), indent=2, default=str))
    x, y, categorical = load_excel(a)
    features = list(x.columns)
    constraints = json.loads(a.clinical_constraints.read_text()) if a.clinical_constraints else {}
    known = set(features + a.outcome_columns)
    for name in constraints.get("tiers", {}):
        if name not in features:
            raise ValueError(f"Unknown clinical tier feature: {name}")
    for key in ["required_edges", "forbidden_edges"]:
        for edge in constraints.get(key, []):
            if len(edge) != 2 or not set(edge) <= known or edge[0] == edge[1]:
                raise ValueError(f"Invalid clinical constraint {edge}")
            if sum(n in a.outcome_columns for n in edge) > 1:
                raise ValueError("Edges between outcomes are prohibited in separate task graphs.")
    splits = list(multitask_folds(y, a.seed))
    if not np.array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(y))):
        raise RuntimeError("Outer folds must partition all rows exactly once.")
    # Validate every fold before fitting any model.
    for train, _ in splits:
        if any(len(np.unique(y[train, t])) != 2 for t in range(3)):
            raise ValueError("Too few minority cases for five-fold training with both classes.")
    metric_rows, prediction_rows = [], []
    all_values, all_x, all_sensitivity = [], [], []
    for fold, (train, test) in enumerate(splits, 1):
        seed_all(a.seed + fold)
        fold_out = out / f"fold_{fold}"
        fold_out.mkdir(exist_ok=True)
        train_x, test_x, cards, vocab = encode_fold(x, train, test, categorical)
        (fold_out / "category_vocabularies.json").write_text(json.dumps(vocab, indent=2))
        np.savez(fold_out / "split_indices.npz", train=train, test=test)
        graphs = [
            graph_from_training(train_x, y[train, t], features, task, a, constraints, fold_out)
            for t, task in enumerate(a.outcome_columns)
        ]
        model = train_model(train_x, y[train], features, cards, graphs, a, device, fold_out)
        logits = predict_components(model, test_x, device)[:, :3]
        probability = torch.sigmoid(torch.from_numpy(logits)).numpy()
        for t, task in enumerate(a.outcome_columns):
            yy, pp = y[test, t], probability[:, t]
            metric_rows.append(
                {
                    "fold": fold,
                    "task": task,
                    "population": "full_oof",
                    "n": len(yy),
                    **metrics(yy, pp),
                }
            )
            for i, row in enumerate(test):
                prediction_rows.append(
                    {
                        "row_id": int(row),
                        "excel_row": int(row) + 2,
                        "fold": fold,
                        "task": task,
                        "y_true": int(y[row, t]),
                        "probability": float(probability[i, t]),
                        "prediction": int(probability[i, t] >= 0.5),
                    }
                )
        if a.shap_method != "none":
            values, samples, sensitivity = explain_fold(
                model, train_x, test_x, test, features, a, device, fold, fold_out
            )
            all_values.append(values)
            all_x.append(samples)
            all_sensitivity.append(sensitivity)
        del model
    fold_metrics = pd.DataFrame(metric_rows)
    fold_metrics.to_csv(out / "fold_metrics.csv", index=False)
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    long = fold_metrics.melt(
        id_vars=["population", "task", "fold", "n"],
        value_vars=METRICS,
        var_name="metric",
        value_name="value",
    )
    summary = (
        long.groupby(["population", "task", "metric"])
        .value.agg(mean="mean", std="std", valid_folds="count")
        .reset_index()
    )
    summary.to_csv(out / "summary_metrics.csv", index=False)
    overall = long.groupby(["population", "fold", "metric"]).value.mean().reset_index()
    overall = (
        overall.groupby(["population", "metric"])
        .value.agg(mean="mean", std="std", valid_folds="count")
        .reset_index()
    )
    overall.to_csv(out / "overall_macro_summary.csv", index=False)
    summary["mean ± SD"] = summary.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
    display = summary.pivot(index=["population", "task"], columns="metric", values="mean ± SD")
    display.to_csv(out / "summary_formatted.csv")
    print(display.to_string())
    print("\nOverall task-macro mean and sample SD across folds:")
    print(overall.to_string(index=False))
    plot_evaluation(predictions, a.outcome_columns, out)
    if all_values:
        plot_importance(all_values, all_x, features, a.outcome_columns, out, a.seed)
        plot_representation_sensitivity(all_sensitivity, features, a.outcome_columns, out)
    (out / "interpretation_notes.txt").write_text(
        "SD is sample SD across five folds, not a confidence interval. AUROC is NaN "
        "when a fold has one class; valid_folds records coverage. Full OOF curves "
        "pool predictions from different fitted models. All held-out rows are evaluated; "
        "no label-based test subset selection is performed. "
        "BCE positive weighting can affect probability calibration. Threshold is fixed "
        "at 0.5. No outer-test tuning or post-hoc calibration is used. Graphs, vocabularies "
        "and weights are learned using training folds only. Private attention masks use "
        "heuristic hybrid DAGs; causal effects are not identified. SHAP explains model "
        "logits, with shared/private decomposition specific to this architecture. "
        "Representation sensitivity measures latent RMS change after replacing one "
        "predictor with training-background values, divided by that pathway's "
        "training-background RMS spread. Near-constant reference pathways are "
        "reported as undefined (NaN). It is a predictive perturbation analysis, "
        "not a causal effect or a SHAP attribution. SHAP and sensitivity use sampled "
        "full-OOF patients, with training-only backgrounds. "
        "Categorical SHAP colors represent fold-local arbitrary codes. A graph-isolated "
        "outcome yields no feature contribution through its private pathway. "
        "All five model checkpoints are saved; no final all-data refit is performed.\n"
    )
    LOG.info("Completed. Results saved to %s", out.resolve())


if __name__ == "__main__":
    main()
