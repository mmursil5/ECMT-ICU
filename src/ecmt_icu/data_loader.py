"""Validate the workbook without fitting any transformations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_excel(a):
    df = pd.read_excel(a.excel_path, sheet_name=a.sheet_name)
    if not all(isinstance(c, str) for c in df.columns):
        raise ValueError("Excel column headers must be strings.")
    if not df.columns.is_unique or len(set(a.outcome_columns)) != 3:
        raise ValueError("Unique predictor names and three distinct outcomes are required.")
    required = set(a.outcome_columns + a.drop_columns)
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
    if set(a.drop_columns) & set(a.outcome_columns):
        raise ValueError("Cannot drop outcome columns.")
    ydf = df[a.outcome_columns]
    if not (ydf.isna() | ydf.isin([0, 1])).all().all():
        raise ValueError("Observed outcomes must be coded 0/1.")
    y = ydf.to_numpy(dtype=np.float32, na_value=np.nan)
    if np.isnan(y).all(axis=1).any():
        raise ValueError("Exclude rows with no observed outcomes before training.")
    if len(y) < 10 or not ((y == 0).any(0) & (y == 1).any(0)).all():
        raise ValueError("Need at least 10 independent rows and both classes per task.")
    x = df.drop(columns=a.outcome_columns + a.drop_columns).copy()
    if x.shape[1] == 0 or x.isna().any().any():
        raise ValueError("Predictors must be present and already imputed; no rows are removed.")
    if a.categorical_columns is None:
        cats = [
            c
            for c in x
            if (not pd.api.types.is_numeric_dtype(x[c]) or pd.api.types.is_bool_dtype(x[c]))
        ]
    else:
        cats = a.categorical_columns
    if len(set(cats)) != len(cats) or not set(cats) <= set(x.columns):
        raise ValueError("Invalid categorical_columns.")
    for c in x.columns:
        if (
            pd.api.types.is_numeric_dtype(x[c])
            and not np.isfinite(x[c].to_numpy(dtype=float)).all()
        ):
            raise ValueError(f"Nonfinite predictor: {c}; supply already imputed data.")
        if c not in cats:
            values = pd.to_numeric(x[c], errors="raise").to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite or float32-unrepresentable predictor: {c}")
    # Original feature order is retained, with no feature selection or transforms.
    return x, y, [x.columns.get_loc(c) for c in cats]
