# Clinically Constrained Graph-Guided and Explainable Multitask Deep Learning for Early ICU Risk Stratification

**ECMT-ICU** jointly predicts in-hospital mortality, prolonged ICU stay, and the need for organ support. A shared FT-Transformer learns patterns across the three outcomes. Each outcome also has a outcome-specific branch that uses a clinically constrained graph to guide attention.

## Features

- **Data preprocessing** fits categorical encodings on each training fold.
- **Graph construction** combines outcome-specific graph discovery with clinical constraints.
- **Multitask learning** combines shared and outcome-specific predictions.
- **Model evaluation** reports discrimination, classification, and calibration across five folds.
- **Explainability** estimates SHAP values for the shared, private, and combined predictions.

## Setup and Configuration

### Installation

Use Python 3.12. If you already have a local copy of this repository, open its directory and skip the clone step. For a new copy, run the following commands from the parent directory.

```bash
git clone https://github.com/mmursil5/ECMT-ICU.git && cd ECMT-ICU
```

From the directory containing `pyproject.toml`, create and activate a virtual environment on macOS or Linux.

```bash
python3.12 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install . &&
python main.py --help
```

In a new terminal session, run `source .venv/bin/activate` from the repository directory before using `python`.

### How to Run

Set `excel_path` in [config.yaml](config.yaml) to the path of your local Excel workbook and update the worksheet and outcome names. Run the framework from the repository root.

```bash
python main.py --config config.yaml
```

### Configuration of `config.yaml`

| Parameter | Description |
| --- | --- |
| `excel_path` | Path to the prepared ICU workbook |
| `sheet_name` | Worksheet containing one independent observation per row |
| `outcome_columns` | Binary columns in order of mortality, prolonged ICU stay, and organ support |
| `output_dir` | Directory for predictions, metrics, graphs, explanations, and model checkpoints |
| `epochs`, `batch_size`, `learning_rate` | Training settings |
| `graph_method` | Graph construction using `pc` or `association` |
| `clinical_constraints` | Optional path to a JSON file specifying tiers, required edges, and forbidden edges |
| `shap_method` | Explanation method, either `permutation`, `kernel`, or `none` |
| `seed` | Random seed for the experiment |

### Input Files

The workbook must contain complete predictors and three outcomes coded as 0 or 1. Remove identifiers and any variables unavailable at prediction time. The clinical dataset is subject to institutional data use agreements and is excluded from this repository.

### Project Structure

| Path | Purpose |
| --- | --- |
| [main.py](main.py) | Runs the framework |
| [config.yaml](config.yaml) | Input paths and experiment settings |
| [src/ecmt_icu/](src/ecmt_icu/) | Data loading, graph construction, model, training, evaluation, and explainability |
| [requirements.txt](requirements.txt) | Python dependencies |
| [pyproject.toml](pyproject.toml) | Package configuration |
