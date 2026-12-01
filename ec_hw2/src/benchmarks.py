from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, overload
import numpy as np

BenchmarkFn = Callable[[np.ndarray], np.ndarray | float]


def _prepare_input(X: np.ndarray, min_dim: int = 1) -> tuple[np.ndarray, bool]:
    """Convert input to 2D float64 array (mu, n) and report if it was 1D."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        is_1d = True
        arr = arr[np.newaxis, :]
    elif arr.ndim == 2:
        is_1d = False
    else:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")

    if arr.shape[0] == 0 or arr.shape[1] < min_dim:
        raise ValueError(
            f"Expected shape (mu >= 1, n >= {min_dim}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or infinite values.")
    return arr, is_1d


def sphere(X: np.ndarray) -> np.ndarray | float:
    """F1. Sphere: f(x) = sum(x_i^2), x_i in [-5.12, 5.12], x* = 0."""
    pop, is_1d = _prepare_input(X, min_dim=1)
    out = np.sum(pop * pop, axis=1)
    return float(out[0]) if is_1d else out


def rosenbrock(X: np.ndarray) -> np.ndarray | float:
    """F2. Rosenbrock: sum_{i=1}^{n-1} [100*(x_{i+1} - x_i^2)^2 + (x_i - 1)^2],
    x_i in [-5, 10], x* = 1.
    """
    pop, is_1d = _prepare_input(X, min_dim=2)
    xi = pop[:, :-1]
    xnext = pop[:, 1:]
    out = np.sum(100.0 * (xnext - xi * xi) ** 2 + (xi - 1.0) ** 2, axis=1)
    return float(out[0]) if is_1d else out


def rastrigin(X: np.ndarray) -> np.ndarray | float:
    """F3. Rastrigin: 10*n + sum(x_i^2 - 10*cos(2*pi*x_i)),
    x_i in [-5.12, 5.12], x* = 0.
    """
    pop, is_1d = _prepare_input(X, min_dim=1)
    n = pop.shape[1]
    out = 10.0 * n + np.sum(pop * pop - 10.0 * np.cos(2.0 * np.pi * pop), axis=1)
    return float(out[0]) if is_1d else out


def ackley(X: np.ndarray) -> np.ndarray | float:
    """F4. Ackley: -20*exp(-0.2*sqrt(mean(x^2))) - exp(mean(cos(2*pi*x))) + 20 + e,
    x_i in [-32.768, 32.768], x* = 0.
    """
    pop, is_1d = _prepare_input(X, min_dim=1)
    term1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(pop * pop, axis=1)))
    term2 = -np.exp(np.mean(np.cos(2.0 * np.pi * pop), axis=1))
    out = term1 + term2 + 20.0 + np.e
    return float(out[0]) if is_1d else out


def griewank(X: np.ndarray) -> np.ndarray | float:
    """F5 (Bonus). Griewank (SFU): sum(x_i^2 / 4000) - prod(cos(x_i / sqrt(i))) + 1,
    1-based index i = 1..n, x_i in [-600, 600], x* = 0.
    Source: https://www.sfu.ca/~ssurjano/griewank.html
    """
    pop, is_1d = _prepare_input(X, min_dim=1)
    n = pop.shape[1]
    sqrt_idx = np.sqrt(np.arange(1, n + 1, dtype=np.float64))
    sum_term = np.sum(pop * pop, axis=1) / 4000.0
    prod_term = np.prod(np.cos(pop / sqrt_idx), axis=1)
    out = sum_term - prod_term + 1.0
    return float(out[0]) if is_1d else out


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    func: BenchmarkFn
    bounds: tuple[float, float]
    x_opt_val: float
    f_opt: float = 0.0
    sfu_url: str = ""

    def optimum(self, n: int) -> np.ndarray:
        return np.full(n, self.x_opt_val, dtype=np.float64)


BENCHMARKS: dict[str, BenchmarkSpec] = {
    "sphere": BenchmarkSpec(
        name="Sphere",
        func=sphere,
        bounds=(-5.12, 5.12),
        x_opt_val=0.0,
        sfu_url="https://www.sfu.ca/~ssurjano/spheref.html",
    ),
    "rosenbrock": BenchmarkSpec(
        name="Rosenbrock",
        func=rosenbrock,
        bounds=(-5.0, 10.0),
        x_opt_val=1.0,
        sfu_url="https://www.sfu.ca/~ssurjano/rosen.html",
    ),
    "rastrigin": BenchmarkSpec(
        name="Rastrigin",
        func=rastrigin,
        bounds=(-5.12, 5.12),
        x_opt_val=0.0,
        sfu_url="https://www.sfu.ca/~ssurjano/rastr.html",
    ),
    "ackley": BenchmarkSpec(
        name="Ackley",
        func=ackley,
        bounds=(-32.768, 32.768),
        x_opt_val=0.0,
        sfu_url="https://www.sfu.ca/~ssurjano/ackley.html",
    ),
    "griewank": BenchmarkSpec(
        name="Griewank",
        func=griewank,
        bounds=(-600.0, 600.0),
        x_opt_val=0.0,
        sfu_url="https://www.sfu.ca/~ssurjano/griewank.html",
    ),
}