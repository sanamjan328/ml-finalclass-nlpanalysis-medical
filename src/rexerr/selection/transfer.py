"""Shared S-shaped transfer and the paired initial population.

``T(v) = sigmoid(v + logit(prior))``. A step of 0 therefore turns a bit on
with probability ``prior`` (0.05), which stays under the 10% size limit.
The same draw from a seed is the initial population for BPSO, GWO, and the
first masks of random search.
"""

from __future__ import annotations

import math

import numpy as np


def shifted_sigmoid(values, prior: float = 0.05):
    """Map a velocity or GWO step to a probability of turning a bit on."""
    if not 0 < prior < 1:
        raise ValueError("prior must be between 0 and 1")
    shift = math.log(prior / (1.0 - prior))
    z = np.asarray(values, dtype=float) + shift
    probabilities = 1.0 / (1.0 + np.exp(-z))
    if np.isscalar(values):
        return float(probabilities)
    return probabilities


def bernoulli_mask(step, rng: np.random.Generator, prior: float) -> np.ndarray:
    """Sample a 0/1 mask. Each bit is on with probability ``T(step)``."""
    probabilities = shifted_sigmoid(step, prior)
    return rng.random(np.shape(probabilities)) < probabilities


def initial_masks(
    rng: np.random.Generator,
    n_agents: int,
    n_features: int,
    bit_probability: float,
) -> np.ndarray:
    """Draw ``n_agents`` masks. Bit ``j`` is on with probability ``bit_probability``."""
    if n_agents < 1 or n_features < 1:
        raise ValueError("n_agents and n_features must be at least 1")
    if not 0 < bit_probability <= 1:
        raise ValueError("bit probability must be in (0, 1]")
    return rng.random((n_agents, n_features)) < bit_probability
