from __future__ import annotations

from typing import Any
import numpy as np
from scipy.stats import ranksums


def euclidean_diversity(pop: np.ndarray, bounds: tuple[float, float]) -> float:
    """Mean Euclidean distance to centroid, normalised by the box diagonal (Part D 4.2)."""
    lo, hi = bounds
    n = pop.shape[1]
    diag = (hi - lo) * np.sqrt(float(n))
    if diag <= 0.0:
        return 0.0
    centroid = np.mean(pop, axis=0)
    dists = np.linalg.norm(pop - centroid, axis=1)
    return float(np.mean(dists) / diag)


def selection_intensity(z_scores: np.ndarray, parent_indices: np.ndarray) -> float:
    """Realised selection intensity I(t) = mean(z_pop) - mean(z_selected) (Part D 4.2).

    Assumes smaller z_i means better individual.
    """
    return float(np.mean(z_scores) - np.mean(z_scores[parent_indices]))


def summarize_errors(errors: np.ndarray, success_tol: float = 1e-4) -> dict[str, float]:
    """Summary statistics required by Part A and Section 5."""
    arr = np.asarray(errors, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "best": float(np.min(arr)),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "worst": float(np.max(arr)),
        "success_rate": float(np.mean(arr < success_tol)),
    }


def holm_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p)
    sorted_p = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for k in range(m):
        val = (m - k) * sorted_p[k]
        if val > running_max:
            running_max = val
        adj_sorted[k] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def wilcoxon_holm(
    comparisons: list[tuple[str, np.ndarray, np.ndarray]],
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Two-sided Wilcoxon rank-sum test with Holm correction across multiple pairs."""
    raw_results: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for label, a, b in comparisons:
        xa = np.asarray(a, dtype=np.float64)
        xb = np.asarray(b, dtype=np.float64)
        if np.all(xa == xa[0]) and np.all(xb == xa[0]):
            stat, pval = 0.0, 1.0
        else:
            res = ranksums(xa, xb, alternative="two-sided")
            stat, pval = float(res.statistic), float(res.pvalue)
        raw_p.append(pval)
        raw_results.append(
            {
                "label": label,
                "statistic": stat,
                "p_raw": pval,
                "median_a": float(np.median(xa)),
                "median_b": float(np.median(xb)),
            }
        )

    p_adj = holm_adjust(raw_p)
    for row, pa in zip(raw_results, p_adj):
        row["p_holm"] = float(pa)
        row["significant"] = bool(pa < alpha)
    return raw_results

def hamming_diversity(pop_bits: np.ndarray) -> float:
    """Mean pairwise Hamming distance divided by L, computed in O(mu * L).

    For bit j with k_j ones among mu individuals, exactly k_j * (mu - k_j)
    unordered pairs differ at bit j, out of mu * (mu - 1) / 2 total pairs.
    """
    mu, L = pop_bits.shape
    if mu < 2 or L == 0:
        return 0.0
    ones = np.sum(pop_bits, axis=0, dtype=np.float64)
    diff_pairs = np.sum(ones * (float(mu) - ones))
    return float(2.0 * diff_pairs / (float(mu) * float(mu - 1) * float(L)))

from dataclasses import dataclass
from src.selection import SelectorFn, boltzmann_weights


@dataclass(frozen=True)
class TakeoverResult:
    generations: int          # generations until full takeover, or g_max if censored
    took_over: bool           # True iff best individual filled 100% of population
    lost_best: bool           # True iff best individual reached 0 copies (drift)
    final_best_fraction: float


def takeover_time(
    mu: int,
    beta: float,
    selector_fn: SelectorFn,
    rng: np.random.Generator,
    *,
    g_max: int = 200,
    init_values: np.ndarray | None = None,
    minimize: bool = True,
) -> TakeoverResult:
    """Measure takeover time under selection ONLY (no variation, no elitism; Part D 4.2).

    Starts from one copy of the best individual (default: evenly spaced values in [0, 1]
    so z_best ≈ -sqrt(3) independent of mu) and iterates selection until all mu slots
    hold the best individual or g_max is reached.
    """
    if mu < 2:
        raise ValueError(f"mu must be >= 2, got {mu}.")

    if init_values is None:
        values = (
            np.linspace(0.0, 1.0, mu, dtype=np.float64)
            if minimize
            else np.linspace(1.0, 0.0, mu, dtype=np.float64)
        )
        best_idx = 0
    else:
        values = np.asarray(init_values, dtype=np.float64).copy()
        if values.shape != (mu,):
            raise ValueError(f"init_values must have shape ({mu},), got {values.shape}.")
        best_idx = int(np.argmin(values) if minimize else np.argmax(values))

    is_best = np.zeros(mu, dtype=bool)
    is_best[best_idx] = True

    for gen in range(1, g_max + 1):
        weights, _ = boltzmann_weights(values, beta, minimize=minimize)
        selected = selector_fn(weights, mu, rng)
        values = values[selected]
        is_best = is_best[selected]

        n_best = int(np.sum(is_best))
        if n_best == mu:
            return TakeoverResult(generations=gen, took_over=True, lost_best=False, final_best_fraction=1.0)
        if n_best == 0:
            return TakeoverResult(generations=g_max, took_over=False, lost_best=True, final_best_fraction=0.0)

    return TakeoverResult(
        generations=g_max,
        took_over=False,
        lost_best=False,
        final_best_fraction=float(np.mean(is_best)),
    )