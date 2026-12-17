"""Headless plotting and export to PNG and PDF."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(path):
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
