# ECMT-ICU

**Clinically Constrained Graph-Guided and Explainable Multitask Deep Learning for Early ICU Risk Stratification**

ECMT-ICU jointly estimates three outcomes from tabular intensive care data. The outcomes, in model order, are **in-hospital mortality**, **prolonged ICU stay** and **need for organ support**. Each prediction combines a shared Transformer representation with a graph-guided pathway specific to that outcome.

This repository contains the research implementation for five-fold cross-validation, graph construction and feature attribution. It includes a synthetic example. The hospital records and trained models are excluded. The software is intended for research use only.

## Quick start

Run the following commands from the repository root using Python 3.12. The example uses a CPU and runs one epoch per fold.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/make_demo.py
python main.py \
  --excel_path data/synthetic_demo.xlsx \
  --clinical_constraints examples/constraints.json \
  --epochs 1 --device cpu --threads 1 \
  --shap_samples 2 --shap_permutations 2 \
  --output_dir outputs/demo
```

On Windows PowerShell, activate with `./.venv/Scripts/Activate.ps1` and enter the training command on one line. Run the generator once. It refuses to overwrite an existing workbook.

The generator creates 80 artificial rows with all eight combinations of the three binary outcomes. Labels are independent of the generated features by design. A completed run produces five fold directories and 240 row–outcome predictions in `outputs/demo/test_predictions.csv`. The example checks the software. Its scores have no clinical interpretation.

```bash
python -m unittest discover -s tests -v
python main.py --help
```

## How the model works

1. **Split and encode.** The pipeline stratifies five folds by joint outcome pattern when feasible. Rare patterns use a round-robin allocation. Each training fold defines its categorical vocabulary, reserving index zero for unseen levels.
2. **Build three graphs.** Each graph uses training predictors and one training outcome. PC estimates a partially directed graph. A heuristic orients unresolved edges, then tier rules and edge constraints shape the graph used in the corresponding private pathway.
3. **Train jointly.** The shared FT-Transformer attends to all feature tokens. Each private encoder uses a Boolean mask that lets a token attend to itself and its graph parents. A learned outcome query reads the private representation. The model adds the shared logit and a gated private logit before applying the sigmoid. Outcome labels never enter the tokenizer.
4. **Evaluate and explain.** The pipeline predicts held-out rows, summarizes metrics and estimates marginal Shapley contributions for the total, shared and gated private logits.

## Using your own data

Supply an analysis-ready Excel workbook with unique text headers and one independent observation per row. Use only predictors available by the intended prediction time. The splitter operates on rows and does not group repeated admissions by patient.

| Input | Requirements |
| --- | --- |
| Worksheet | Defaults to `Sheet1`. Use `--sheet_name` to change it. |
| Outcomes | Three complete binary columns, in order. Defaults are `mortality`, `prolonged_stay`, `organ_support`. Both classes must occur in each training fold. |
| Predictors | At least one complete predictor. Numeric values must be finite. The loader performs no imputation, scaling or feature selection. |
| Categories | Non-numeric, Boolean and binary 0/1 columns are detected automatically. Passing `--categorical_columns` replaces the entire detected list. |
| Exclusions | Every remaining column is a predictor. Remove identifiers, other labels and post-outcome variables before training or list them in `--drop_columns`. |

For example, if the worksheet uses alternative outcome headers, preserve their order because the clinical rules depend on task position.

```bash
python main.py \
  --excel_path data/cohort.xlsx --sheet_name Sheet1 \
  --outcome_columns Mortality Prolong_ICU_stay "Organ Support" \
  --graph_method pc --ci_test fisherz --graph_alpha 0.05 \
  --epochs 30 --batch_size 64 --seed 42 \
  --output_dir outputs/cohort
```

Define the observation window, outcome criteria and cohort eligibility before running this code. If preprocessing requires estimating parameters from data, fit those transformations inside the training folds to avoid leakage. The clinical cohort assembly and upstream preprocessing are outside this repository.

### Clinical constraints

[examples/constraints.json](examples/constraints.json) illustrates the JSON format using the synthetic workbook. Its edges are examples, not a validated study specification. Use exact worksheet column names, including capitalization, and review the rules for your cohort.

- `tiers` assigns numeric ordering to predictors. The defaults use name-based rules for demographics (0), chronic conditions (1), other features (2) and selected treatment terms (3). Each outcome is a sink at tier 4.
- `required_edges` and `forbidden_edges` contain ordered pairs of parent and child names. Required edges must obey the tiers and preserve acyclicity. To exclude both directions, forbid both ordered pairs.
- The implementation also checks predictor names for illustrative task-specific links, including GCS for mortality and respiratory features for organ support. Inspect [clinical_graph.py](clinical_graph.py) and the exported edge lists before interpreting the graphs.

The default PC method uses Fisher's Z test. If PC fails, the code logs a warning and falls back to Bonferroni-filtered Spearman associations. Check each fold's `*_graph_metadata.json` for the method actually used. Association mode can also be selected with `--graph_method association`. Graphs guide private attention and do not establish causal effects.

### Training and explanations

The default experiment uses 30 epochs, batch size 64, embedding size 32, four heads, two shared and two private layers, dropout 0.15, AdamW with learning rate 0.0003 and seed 42. The default loss weights positive examples by the training fold's negative-to-positive ratio for each outcome. The classification threshold is fixed at 0.5.

The built-in permutation estimator uses 16 held-out samples per fold, 16 training background rows and eight permutations by default. Use `--shap_method none` to skip explanations. For optional Kernel SHAP, install `shap` separately and specify `--shap_method kernel`. If Kernel SHAP fails, the code logs a warning and uses the permutation estimator. Attributions are on the logit scale. Categorical color values are fold-specific codes with no intrinsic order.

## Reading the results

Start with `summary_metrics.csv` and filter to **full_oof**. Every row contributes once per outcome to this out-of-fold evaluation. The secondary **balanced_subset** uses held-out labels to select a subset for each fold. Its prevalence and calibration can differ from the full cohort. Class weighting can also affect probability calibration.

| Output | What to inspect |
| --- | --- |
| `fold_metrics.csv`, `summary_metrics.csv` | Accuracy, precision, recall, F1, AUROC and Brier score by task. The summary reports fold means, sample standard deviations and valid fold counts. |
| `calibration_statistics.csv` | Pooled prevalence, mean predicted probability, calibration difference, expected calibration error and average precision. |
| `test_predictions.csv`, `test_balance_report.csv` | Row-level predictions and the class counts retained by the balancing procedure. |
| `fold_*/` | Training history, split indices, category mappings, graphs, graph metadata and one checkpoint per fold. There is no final all-data refit. |
| `fold_*/shap_values.npz`, `feature_importance_summary.csv` | Sample-level attributions and mean absolute importance by task and component when explanations are enabled. |

**Keep real runs private.** Predictions include true labels and worksheet row references. Explanation archives contain feature values. Checkpoints, vocabulary files and logs may contain sensitive information. Use a separate output directory for each run and keep all real data and results out of version control.

## Source files

| Module | Role |
| --- | --- |
| [main.py](main.py) · [config.py](config.py) | Experiment orchestration and command-line parameters |
| [data_loader.py](data_loader.py) · [dataset.py](dataset.py) | Input checks, encoding, fold assignment and balancing |
| [clinical_graph.py](clinical_graph.py) | Graph discovery, constraints and export |
| [feature_transformer.py](feature_transformer.py) · [ecmt_icu.py](ecmt_icu.py) | Tokenization, Transformer layers, shared and private pathways, multitask loss |
| [train.py](train.py) · [evaluation.py](evaluation.py) | Training, prediction, metrics and calibration |
| [explainability.py](explainability.py) | Shapley estimation and importance plots |
| [plotting.py](plotting.py) · [utils.py](utils.py) | Figure export, reproducible seeds and file naming |

## Data availability and citation

The clinical data were obtained from participating healthcare institutions under data use agreements. The authors cannot distribute the records. Access requests are subject to the relevant institutions' terms and approvals.

When referencing this work, cite the accompanying manuscript *Clinically Constrained Graph-Guided and Explainable Multitask Deep Learning for Early ICU Risk Stratification* and identify the repository commit used for your experiment.
