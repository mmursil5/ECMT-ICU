"""Command-line options for the ECMT-ICU cross-validation experiment."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import yaml


def _config_args(path, parser):
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not isinstance(settings, dict):
        parser.error("The configuration must be a mapping of option names to values.")
    args = []
    for key, value in settings.items():
        if value is None or value is False:
            continue
        args.append(f"--{key}")
        if value is not True:
            args.extend(map(str, value if isinstance(value, list) else [value]))
    return args


def arguments():
    config = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config.add_argument("--config", type=Path, help="Path to a YAML configuration file.")
    p = argparse.ArgumentParser(
        parents=[config], description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--excel_path", required=True, help="Path to an analysis-ready Excel workbook.")
    p.add_argument("--sheet_name", default="Sheet1")
    p.add_argument(
        "--outcome_columns",
        nargs=3,
        help="Column names in order of mortality, prolonged ICU stay, and organ support.",
        default=["mortality", "prolonged_stay", "organ_support"],
    )
    p.add_argument("--drop_columns", nargs="*", default=[])
    p.add_argument(
        "--categorical_columns",
        nargs="*",
        default=None,
        help="Override automatic detection; pass no values for all continuous.",
    )
    p.add_argument("--output_dir", default="ecmt_manuscript_outputs")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--embedding_dim", type=int, default=64)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--transformer_layers", type=int, default=3)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--lambda_graph", type=float, default=0.05)
    p.add_argument("--inner_folds", type=int, default=5)
    p.add_argument("--learning_rates", nargs="+", type=float)
    p.add_argument("--flow_permutations", type=int, default=16)
    p.add_argument("--flow_samples", type=int, default=16)
    p.add_argument("--empty_graph_policy", choices=["error", "uniform"], default="uniform")
    p.add_argument("--graph_alpha", type=float, default=0.01)
    p.add_argument(
        "--clinical_constraints",
        type=Path,
        default=None,
        help="Optional JSON with aliases, timing exceptions and conditional directions (Table S2).",
    )
    p.add_argument(
        "--shap_method", choices=["permutation", "kernel", "none"], default="permutation"
    )
    p.add_argument("--shap_samples", type=int, default=16, help="Held-out rows per fold.")
    p.add_argument("--shap_background", type=int, default=16)
    p.add_argument("--shap_permutations", type=int, default=8)
    p.add_argument("--shap_nsamples", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    options, argv = config.parse_known_args()
    path = options.config if len(sys.argv) > 1 else Path("config.yaml")
    if path is not None:
        argv = _config_args(path, p) + argv
    a = p.parse_args(argv)
    del a.config
    positive = [
        a.epochs,
        a.flow_samples,
        a.batch_size,
        a.embedding_dim,
        a.num_heads,
        a.transformer_layers,
        a.hidden_dim,
        a.threads,
        a.shap_samples,
        a.shap_background,
        a.shap_permutations,
    ]
    if min(positive) < 1 or a.embedding_dim % a.num_heads:
        p.error("Positive sizes required; embedding_dim must be divisible by num_heads.")
    if not (0 <= a.dropout < 1 and 0 < a.graph_alpha < 1):
        p.error("Invalid dropout or graph_alpha.")
    if a.learning_rate <= 0 or a.weight_decay < 0:
        p.error("learning_rate must be positive and weight_decay nonnegative.")
    if not math.isfinite(a.lambda_graph) or a.lambda_graph < 0:
        p.error("lambda_graph must be finite and nonnegative.")
    if a.inner_folds < 2 or a.flow_permutations < 0:
        p.error("Use at least two inner folds and a nonnegative flow permutation count.")
    if not a.learning_rates:
        a.learning_rates = list(dict.fromkeys([a.learning_rate, 0.0003]))
    if any(not math.isfinite(v) or v <= 0 for v in a.learning_rates):
        p.error("All grid learning rates must be positive and finite.")
    return a
