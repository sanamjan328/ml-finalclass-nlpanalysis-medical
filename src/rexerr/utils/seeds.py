"""Seed helpers. Scripts pass these seeds into samplers; they do not rely on hidden global state alone."""

from __future__ import annotations

import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed the Python and NumPy global generators."""
    random.seed(seed)
    np.random.seed(seed)


def seed_sequence(base_seed: int, n: int) -> list[int]:
    """``n`` consecutive seeds starting at ``base_seed``. Seed ``s`` pairs BPSO, GWO, and random search."""
    if n < 1:
        raise ValueError("n must be at least 1")
    return [base_seed + offset for offset in range(n)]
