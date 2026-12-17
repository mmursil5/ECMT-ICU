"""Reproducible seeds and file naming."""

from __future__ import annotations

import random
import re

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def slug(s):
    return re.sub(r"[^\w.-]+", "_", str(s))
