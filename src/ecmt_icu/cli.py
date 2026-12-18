"""Nested five-fold validation of ECMT-ICU."""

import json
import logging
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .clinical_graph import validate_rules
from .config import arguments
from .data_loader import load_excel
from .dataset import multitask_folds
from .evaluation import METRICS, metrics, plot_evaluation
from .explainability import (
    explain_fold,
    plot_importance,
    plot_representation_sensitivity,
)
from .nested import select_and_refit
from .utils import seed_all

LOG = logging.getLogger("icu")


def main():
    a = arguments()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a new output_dir to avoid mixing different runs.")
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
    x, y, categorical = load_excel(a)
    features = list(x.columns)
    constraints = json.loads(a.clinical_constraints.read_text()) if a.clinical_constraints else {}
    validate_rules(features, a.outcome_columns, constraints)
    (out / "constraints.json").write_text(json.dumps(constraints, indent=2))
    (out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    splits = list(multitask_folds(y, a.seed))
    assert np.array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(y)))
    rows, predictions = [], []
    vals, samples, sensitivity, flows = [], [], [], []
    for fold, (train, test) in enumerate(splits, 1):
        folder = out / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        inner = list(multitask_folds(y[train], a.seed + fold, a.inner_folds))
        indices = {"train": train, "test": test}
        for j, (fit, val) in enumerate(inner, 1):
            indices[f"inner_{j}_train"] = train[fit]
            indices[f"inner_{j}_validation"] = train[val]
        np.savez(folder / "split_indices.npz", **indices)
        b = copy(a)
        b.seed = a.seed + fold
        target = folder / "ecmt"
        target.mkdir(exist_ok=True)
        LOG.info("ECMT-ICU outer fold %s", fold)
        fitted = select_and_refit(
            x.iloc[train], y[train], inner, b, categorical, constraints, device, target
        )
        prob = fitted.predict(x.iloc[test])
        for t, task in enumerate(a.outcome_columns):
            mask = np.isfinite(y[test, t])
            rows.append(
                dict(
                    model="ecmt",
                    fold=fold,
                    task=task,
                    n=int(mask.sum()),
                    **metrics(y[test, t][mask], prob[mask, t]),
                )
            )
            for i in np.flatnonzero(mask):
                predictions.append(
                    dict(
                        model="ecmt",
                        fold=fold,
                        task=task,
                        row_id=int(test[i]),
                        excel_row=int(test[i]) + 2,
                        y_true=int(y[test[i], t]),
                        probability=float(prob[i, t]),
                        prediction=int(prob[i, t] >= 0.5),
                    )
                )
        tr, te = fitted.encode(x.iloc[train]), fitted.encode(x.iloc[test])
        if a.shap_method != "none":
            v, s, r = explain_fold(
                fitted.model_, tr, te, test, features, a, device, fold, target
            )
            vals.append(v)
            samples.append(s)
            sensitivity.append(r)
        if a.flow_permutations:
            from .flow import explain_edges
            flows.append(explain_edges(fitted, tr, te, test, a, fold, target))
        pd.DataFrame(rows).to_csv(out / "fold_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(out / "test_predictions.csv", index=False)
    table = pd.DataFrame(rows)
    summary = table.groupby(["model", "task"])[METRICS].agg(["mean", "std", "count"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(out / "summary_metrics.csv")
    print(summary[[m + "_mean" for m in METRICS]].to_string())
    plot_evaluation(pd.DataFrame(predictions), a.outcome_columns, out)
    if vals:
        plot_importance(vals, samples, features, a.outcome_columns, out, a.seed)
        plot_representation_sensitivity(sensitivity, features, a.outcome_columns, out)
    if flows:
        from .flow import summarize

        summarize(pd.concat(flows, ignore_index=True), out)
    LOG.info("Completed nested validation. Results in %s", out.resolve())


if __name__ == "__main__":
    main()
