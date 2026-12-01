from __future__ import annotations

import math
import numpy as np

from src.benchmarks import BENCHMARKS, ackley, griewank, rastrigin, rosenbrock, sphere


# Common test point inside the domain of all 5 benchmarks:
# [-5.12, 5.12], [-5, 10], [-32.768, 32.768], and [-600, 600].
SFU_TEST_POINT = np.array([1.5, -2.0, 0.5, 3.0, -1.0], dtype=np.float64)

# Fill these in after running the official SFU MATLAB/R implementations at SFU_TEST_POINT:
#   Sphere:     https://www.sfu.ca/~ssurjano/spheref.html
#   Rosenbrock: https://www.sfu.ca/~ssurjano/rosen.html
#   Rastrigin:  https://www.sfu.ca/~ssurjano/rastr.html
#   Ackley:     https://www.sfu.ca/~ssurjano/ackley.html
#   Griewank:   https://www.sfu.ca/~ssurjano/griewank.html
SFU_REFERENCE_VALUES: dict[str, float | None] = {
    "sphere": 16.5,
    "rosenbrock": 13801,
    "rastrigin": 56.5,
    "ackley": 7.58957421764878,
    "griewank": 1.00345054715516,
}


def _scalar_reference(name: str, x: np.ndarray) -> float:
    """Independent pure-Python scalar implementation to catch vectorization/indexing bugs."""
    n = len(x)
    if name == "sphere":
        return sum(xi * xi for xi in x)
    if name == "rosenbrock":
        return sum(100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (x[i] - 1.0) ** 2 for i in range(n - 1))
    if name == "rastrigin":
        return 10.0 * n + sum(xi * xi - 10.0 * math.cos(2.0 * math.pi * xi) for xi in x)
    if name == "ackley":
        s1 = sum(xi * xi for xi in x) / n
        s2 = sum(math.cos(2.0 * math.pi * xi) for xi in x) / n
        return -20.0 * math.exp(-0.2 * math.sqrt(s1)) - math.exp(s2) + 20.0 + math.e
    if name == "griewank":
        s = sum(xi * xi / 4000.0 for xi in x)
        p = 1.0
        for i, xi in enumerate(x, start=1):  # 1-based index per SFU definition
            p *= math.cos(xi / math.sqrt(i))
        return s - p + 1.0
    raise ValueError(name)


def test_global_optima_zero() -> None:
    """Every benchmark must return 0 at x* (within floating-point tolerance)."""
    for key, spec in BENCHMARKS.items():
        for n in (2, 10, 30):
            x_opt = spec.optimum(n)
            val_1d = spec.func(x_opt)
            val_2d = spec.func(np.tile(x_opt, (5, 1)))
            assert isinstance(val_1d, float)
            assert abs(val_1d - spec.f_opt) < 1e-12, f"{key} (n={n}) gave {val_1d}"
            assert isinstance(val_2d, np.ndarray) and val_2d.shape == (5,)
            assert np.allclose(val_2d, spec.f_opt, atol=1e-12)
    print("[PASS] test_global_optima_zero")


def test_vectorized_vs_scalar_and_positivity() -> None:
    """Vectorized population evaluation must match scalar math and stay > 0 off x*."""
    rng = np.random.default_rng(2026)
    for key, spec in BENCHMARKS.items():
        lo, hi = spec.bounds
        for n in (5, 10, 30):
            X = rng.uniform(lo, hi, size=(32, n))
            vec_vals = spec.func(X)
            assert isinstance(vec_vals, np.ndarray) and vec_vals.shape == (32,)
            scalar_vals = np.array([_scalar_reference(key, X[i]) for i in range(32)])
            assert np.allclose(vec_vals, scalar_vals, rtol=1e-12, atol=1e-12), f"Mismatch in {key}"
            assert np.all(vec_vals >= 0.0)

            # Small perturbation away from x* must strictly increase cost
            x_near = spec.optimum(n) + 1e-3
            assert float(spec.func(x_near)) > 0.0
    print("[PASS] test_vectorized_vs_scalar_and_positivity")


def test_input_validation() -> None:
    """Invalid shapes, NaNs, or Rosenbrock with n < 2 must raise ValueError."""
    for bad in (np.empty((0, 5)), np.array([np.nan, 0.0]), np.zeros((2, 2, 2))):
        try:
            sphere(bad)
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass

    try:
        rosenbrock(np.array([1.0]))
        raise AssertionError("Expected ValueError for 1D Rosenbrock")
    except ValueError:
        pass
    print("[PASS] test_input_validation")


def test_sfu_reference_values() -> None:
    """Cross-check against SFU MATLAB/R code at SFU_TEST_POINT.

    Run the official SFU code at x = [1.5, -2.0, 0.5, 3.0, -1.0] and paste the
    outputs into SFU_REFERENCE_VALUES above to activate strict assertions.
    """
    print(f"\n=== SFU Cross-Check at x = {SFU_TEST_POINT.tolist()} ===")
    pending = []
    for key, spec in BENCHMARKS.items():
        got = float(spec.func(SFU_TEST_POINT))
        ref = SFU_REFERENCE_VALUES[key]
        if ref is None:
            pending.append(key)
            print(f"{spec.name:<11} | Python = {got:.15g} | SFU ref = PENDING ({spec.sfu_url})")
        else:
            diff = abs(got - ref)
            print(f"{spec.name:<11} | Python = {got:.15g} | SFU ref = {ref:.15g} | |diff| = {diff:.3e}")
            assert np.isclose(got, ref, rtol=1e-12, atol=1e-12), f"{key} differs from SFU ref!"

    if pending:
        print(f"[PENDING] Fill SFU_REFERENCE_VALUES for: {', '.join(pending)}")
    else:
        print("[PASS] test_sfu_reference_values")


if __name__ == "__main__":
    test_global_optima_zero()
    test_vectorized_vs_scalar_and_positivity()
    test_input_validation()
    test_sfu_reference_values()