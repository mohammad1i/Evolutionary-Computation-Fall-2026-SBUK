from __future__ import annotations

from typing import Callable
import numpy as np

SelectorFn = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


def _weights_to_cdf(weights: np.ndarray) -> np.ndarray:
    """Validate non-negative weights and build a numerically safe CDF.

    Handles:
    - All-zero weights -> falls back to uniform selection.
    - Extremely large weights -> scales by max(w) before summing to prevent overflow.
    - Trailing zero weights -> clamps CDF to 1.0 from the last positive weight onward
      so floating-point rounding never selects a zero-weight individual.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"weights must be a non-empty 1D array, got shape {w.shape}.")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must contain only finite values (no NaN or inf).")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative.")

    w_max = float(np.max(w))
    if w_max == 0.0:
        p = np.full(w.size, 1.0 / w.size, dtype=np.float64)
        cdf = np.cumsum(p)
        cdf[-1] = 1.0
        return cdf

    w_scaled = w / w_max  # in [0, 1]; prevents sum overflow
    p = w_scaled / float(np.sum(w_scaled))
    cdf = np.cumsum(p)
    last_pos = int(np.flatnonzero(w > 0.0)[-1])
    cdf[last_pos:] = 1.0
    return cdf


def select_rws(weights: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    """Roulette Wheel Selection (Algorithm 1) via vectorized binary search.

    Complexity: O(mu + M log mu).
    """
    if M < 0:
        raise ValueError(f"M must be non-negative, got {M}.")
    cdf = _weights_to_cdf(weights)
    if M == 0:
        return np.empty(0, dtype=np.int64)

    r = rng.random(M)  # U[0, 1)
    # side='right' finds first i with cdf[i] > r, matching `while C <= r`
    indices = np.searchsorted(cdf, r, side="right")
    return np.clip(indices, 0, cdf.size - 1).astype(np.int64, copy=False)


def select_sus(weights: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    """Stochastic Universal Sampling (Baker, 1987; Algorithm 2) with final shuffle.

    Draws a single u ~ U[0, 1) to form M equally spaced pointers (u + k) / M,
    maps pointers via searchsorted on the normalized CDF (mathematically identical
    to the two-pointer walk of Algorithm 2), and shuffles before returning.
    """
    if M < 0:
        raise ValueError(f"M must be non-negative, got {M}.")
    cdf = _weights_to_cdf(weights)
    if M == 0:
        return np.empty(0, dtype=np.int64)

    u = rng.random()  # single random draw in [0, 1)
    pointers = (u + np.arange(M, dtype=np.float64)) / float(M)
    # Guard against float64 rounding pushing the final pointer to 1.0
    pointers = np.minimum(pointers, np.nextafter(1.0, 0.0))

    indices = np.searchsorted(cdf, pointers, side="right")
    indices = np.clip(indices, 0, cdf.size - 1).astype(np.int64, copy=False)
    rng.shuffle(indices)
    return indices


def inverse_fitness_weights(costs: np.ndarray) -> np.ndarray:
    """Inverse fitness mapping for minimisation (Section 1.3):
        w_i = 1 / (1 + f_i - f_min).
    """
    f = np.asarray(costs, dtype=np.float64)
    if f.ndim != 1 or f.size == 0:
        raise ValueError(f"costs must be a non-empty 1D array, got shape {f.shape}.")
    if not np.all(np.isfinite(f)):
        raise ValueError("costs must contain only finite values.")
    f_min = float(np.min(f))
    return 1.0 / (1.0 + (f - f_min))


def boltzmann_weights(
    values: np.ndarray,
    beta: float,
    minimize: bool = True,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardised Boltzmann weights (Part D, Eq. 1) with log-sum-exp shift.

    For minimisation: z_i = (f_i - mean) / (std + eps).
    For maximisation (e.g. N-Queens): z_i = -(phi_i - mean) / (std + eps).
    Weights are computed as exp((-beta * z_i) - max(-beta * z)), preventing
    exp overflow and all-zero underflow while preserving exact probabilities.

    Returns (weights, z_scores) where smaller z_i is always better.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise ValueError(f"values must be a non-empty 1D array, got shape {v.shape}.")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must contain only finite values.")
    if not np.isfinite(beta):
        raise ValueError(f"beta must be finite, got {beta}.")

    z = (v - float(np.mean(v))) / (float(np.std(v)) + eps)
    if not minimize:
        z = -z

    logits = -float(beta) * z
    shifted = logits - float(np.max(logits))
    weights = np.exp(shifted)
    return weights, z