# ECMT-ICU

**Clinically Constrained Graph-Guided and Explainable Multitask Deep Learning for Early ICU Risk Stratification**

The model predicts in-hospital mortality, longer ICU stay and organ support from the same admission. It uses one shared encoder, three graph-derived contexts, residual branches and concatenation-based fusion.

This is a new implementation based on the manuscript and Supplementary Table S2. The archive contains no clinical data, trained clinical models or replicated study scores. Old graph-masked private Transformer checkpoints are incompatible. See [METHODS.md](METHODS.md) for the exact conventions, including details that were unspecified in the paper.

## Installation and verification

From the extracted ECMT-ICU directory, use Python 3.12. On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m unittest discover -s tests -v
python tests/smoke.py
```

The smoke test generates a temporary 200-row workbook, runs ECMT-ICU with five inner and five outer folds, and checks the predictions and graph explanations. It shortens training to one epoch. It deletes temporary data after checking the outputs. Scores from this test have no clinical interpretation.

## Using an analysis-ready workbook

Run these commands from the project root. Replace the workbook path and use a new output directory for each run.

```bash
python main.py --config config.yaml --excel_path /path/to/icu.xlsx --output_dir outputs/study
```

- In config.yaml, set the sheet and the three outcome names in the order mortality, longer stay, organ support. For example, use `outcome_columns: [Mortality, Prolong_ICU_stay, "Organ Support"]` if these are the actual column headers.
- Enter one independent observation per row. Outcomes must be binary 0/1 or blank. Every row must have at least one observed outcome. Both classes must be represented in each training split for each task. Predictions in the evaluation CSV use only the available labels for each outcome.
- Every remaining column is a predictor unless listed in `drop_columns`. Exclude identifiers, other labels, future information and nonclinical helper columns. Partitioning is row-based. Repeated patient admissions require a patient-grouped split before scientific use.
- Supply complete predictor values. The separate raw-data extraction, predictor imputation, scaling, Supplementary Table S1 complete-case rerun and paired hypothesis tests are outside this package. Never fit a data-dependent transformation to the whole workbook before validation. If required, implement it inside FoldEstimator.fit and apply the training parameters in encode.
- Text, Boolean and training-fold binary columns default to categorical embeddings. If categorical features are stored as numeric codes, explicitly list **all** categorical and binary columns in `categorical_columns`. Unknown categories receive index zero. Inspect the recorded vocabulary for each fold.
- Review `constraints.json` for the two timing assumptions in Table S2 and any nonstandard column names. S2 rules are built into clinical_graph.py. Optional aliases use exact workbook headers as keys and the Table S2 names as values.
- The full run can be expensive. With two candidates and five inner splits it fits 11 times per outer fold, or 55 fits in total. Use `--help` for options. `--shap_method none` disables feature SHAP and sensitivity together. `--flow_permutations 0` independently disables edge attribution.
- For a separate cohort use a new workbook and new output directory. Each run starts from scratch.

## Outputs

| Path | Contents |
|---|---|
| config.json, constraints.json, run.log | Run arguments, conditional rules and warnings, including any uniform context fallback |
| fold_N/split_indices.npz | Outer train/test and inner fit/validation indices in original zero-based row order |
| fold_N/ecmt/inner_search.csv, selection.json | Grid scores for every candidate and chosen hyperparameters |
| fold_N/ecmt/ | Category mappings, fitted neural checkpoint, graph and loss files where relevant |
| fold_N/ecmt/ | PC matrices, refined DAGs, feature weights, pair support, per-sample SHAP and flow, conservation checks, attributed GraphML |
| fold_metrics.csv, test_predictions.csv | Fold-level metrics and evaluated out-of-fold predictions with row IDs |
| summary_metrics.csv | Fold means, standard deviations and valid counts |
| clinical_edge_flow.csv, edge_flow_summary.csv | Clinical graph edges and all computational edges, respectively |
| representation_sensitivity_heatmap.csv, feature_importance_summary.csv | Branch sensitivity and mean absolute SHAP by outcome |

The generated files may contain sensitive data or row identifiers. Store them inside the approved research environment. Do not commit them with source code.
