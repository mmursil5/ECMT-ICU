"""Create a small, entirely artificial Excel workbook for a software check."""

from pathlib import Path

import numpy as np
import pandas as pd


def make_demo():
    # Include each joint outcome ten times to exercise all five folds.
    rng = np.random.default_rng(42)
    codes = rng.permutation(np.repeat(np.arange(8), 10))
    n = len(codes)
    return pd.DataFrame(
        {
            "Age": rng.integers(18, 90, n),
            "SurgeryType": rng.choice(["none", "elective", "urgent"], n),
            "IsChronicDialysis": rng.binomial(1, 0.2, n),
            "RespiratoryRate": rng.integers(10, 35, n),
            "GCSTotal": rng.integers(3, 16, n),
            "mortality": (codes >> 2) & 1,
            "prolonged_stay": (codes >> 1) & 1,
            "organ_support": codes & 1,
        }
    )


if __name__ == "__main__":
    path = Path("data") / "synthetic_demo.xlsx"
    path.parent.mkdir(exist_ok=True)
    # Avoid replacing an existing workbook.
    with path.open("xb") as workbook:
        make_demo().to_excel(workbook, sheet_name="Sheet1", index=False, engine="openpyxl")
    print(f"Wrote {path}. All rows are artificial and have no clinical interpretation.")
