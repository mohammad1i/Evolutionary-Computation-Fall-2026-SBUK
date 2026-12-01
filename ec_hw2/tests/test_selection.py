from __future__ import annotations

import numpy as np

from src.selection import (
    boltzmann_weights,
    inverse_fitness_weights,
    select_rws,
    select_sus,
)


def _reference_sus_unshuffled(weights: np.ndarray, M: int, u: float) -> np.ndarray:
    """Literal two-pointer Algorithm 2 (without shuffle) for equivalence testing."""
    w = np.asarray(weights, dtype=np.float64)
    W = float(np.sum(w))
    d = W / float(M)
    r = u * d
    i = 0
    C = float(w[0])
    out = np.empty(M, dtype=np.int64)
    for k in range(M):
        p = r + k * d
        while C <= p and i < w.size - 1:
            i += 1
            C += float(w[i])
        out[k] = i
    return out


def test_edge_cases() -> None:
    rng = np.random.default_rng(42)

    # 1. All-zero weights -> uniform fallback
    zeros = np.zeros(10)
    for fn in (select_rws, select_sus):
        idx = fn(zeros, 50, rng)
        assert idx.shape == (50,) and idx.dtype == np.int64
        assert np.all((idx >= 0) & (idx < 10))

    # 2. Zero-weight entries (start, middle, end) must never be selected
    w_sparse = np.array([0.0, 2.0, 0.0, 3.0, 0.0])
    for fn in (select_rws, select_sus):
        for _ in range(2000):
            idx = fn(w_sparse, 20, rng)
            assert np.all((idx == 1) | (idx == 3))

    # 3. Overflow protection on huge weights
    huge = np.array([1e308, 1e308, 0.0])
    for fn in (select_rws, select_sus):
        idx = fn(huge, 100, rng)
        assert np.all((idx == 0) | (idx == 1))

    # 4. M == 0
    for fn in (select_rws, select_sus):
        assert fn(np.array([1.0, 2.0]), 0, rng).size == 0

    # 5. Invalid inputs raise ValueError
    for bad in (np.array([-1.0, 2.0]), np.array([np.nan, 1.0]), np.array([np.inf, 1.0]), np.array([])):
        for fn in (select_rws, select_sus):
            try:
                fn(bad, 5, rng)
                raise AssertionError(f"Expected ValueError for {bad}")
            except ValueError:
                pass

    # 6. Boltzmann overflow protection & shift/scale invariance
    costs = np.array([0.0, 1.0, 2.0, 5.0, 100.0])
    w_extreme, _ = boltzmann_weights(costs, beta=1000.0)
    assert np.all(np.isfinite(w_extreme)) and np.max(w_extreme) == 1.0
    assert np.all(select_sus(w_extreme, 20, rng) == 0)

    w1, _ = boltzmann_weights(costs, beta=2.0)
    w2, _ = boltzmann_weights(500.0 * costs + 1234.5, beta=2.0)
    assert np.allclose(w1 / w1.sum(), w2 / w2.sum(), atol=1e-12)

    # Identical costs (zero std) -> uniform weights
    w_flat, z_flat = boltzmann_weights(np.full(5, 7.0), beta=4.0)
    assert np.allclose(w_flat, 1.0) and np.allclose(z_flat, 0.0)

    # 7. Inverse fitness mapping
    w_inv = inverse_fitness_weights(np.array([10.0, 11.0, 19.0]))
    assert np.allclose(w_inv, [1.0, 0.5, 0.1])

    # 8. Exact equivalence between vectorized select_sus and Algorithm 2 (before shuffle)
    w_rand = rng.uniform(0.1, 10.0, size=25)
    for trial in range(50):
        rng_a = np.random.default_rng(1000 + trial)
        rng_b = np.random.default_rng(1000 + trial)
        u = rng_a.random()
        ref = _reference_sus_unshuffled(w_rand, 30, u)
        got = select_sus(w_rand, 30, rng_b)
        assert np.array_equal(np.sort(got), ref)

    # 9. SUS output is actually shuffled (not always sorted)
    unsorted_seen = any(
        not np.all(np.diff(select_sus(w_rand, 30, rng)) >= 0) for _ in range(20)
    )
    assert unsorted_seen

    print("[PASS] test_edge_cases")


def test_c5_empirical_moments(n_trials: int = 100_000) -> None:
    """Part C5: 10^5 trials verifying E[n_i], Var[n_i], and SUS minimum spread."""
    # Power-of-two sum (32) and M=8: exact binary fractions covering 0, <1, integer, >1
    weights = np.array([0.0, 1.0, 3.0, 4.0, 11.0, 13.0], dtype=np.float64)
    mu = weights.size
    M = 8
    p = weights / np.sum(weights)
    mp = M * p
    theo_var_rws = mp * (1.0 - p)
    frac = mp - np.floor(mp)
    theo_var_sus = frac * (1.0 - frac)
    floor_mp = np.floor(mp).astype(np.int64)
    ceil_mp = np.ceil(mp).astype(np.int64)

    rng_rws = np.random.default_rng(2026)
    rng_sus = np.random.default_rng(2026)

    counts_rws = np.empty((n_trials, mu), dtype=np.int32)
    counts_sus = np.empty((n_trials, mu), dtype=np.int32)

    for t in range(n_trials):
        counts_rws[t] = np.bincount(select_rws(weights, M, rng_rws), minlength=mu)
        counts_sus[t] = np.bincount(select_sus(weights, M, rng_sus), minlength=mu)

    emp_mean_rws = counts_rws.mean(axis=0)
    emp_var_rws = counts_rws.var(axis=0, ddof=1)
    emp_mean_sus = counts_sus.mean(axis=0)
    emp_var_sus = counts_sus.var(axis=0, ddof=1)
    sus_min = counts_sus.min(axis=0)
    sus_max = counts_sus.max(axis=0)

    print(f"\n=== Part C5 Empirical Verification (n_trials={n_trials:,}, M={M}) ===")
    header = (
        f"{'i':>2} | {'p_i':>7} | {'M*p_i':>6} | {'RWS Mean':>9} | {'SUS Mean':>9} | "
        f"{'Theo RWS Var':>12} | {'RWS Var':>9} | {'Theo SUS Var':>12} | {'SUS Var':>9} | "
        f"{'SUS [min,max]':>13} | {'[fl,cl]':>7}"
    )
    print(header)
    print("-" * len(header))
    for i in range(mu):
        print(
            f"{i:>2} | {p[i]:>7.5f} | {mp[i]:>6.2f} | {emp_mean_rws[i]:>9.5f} | "
            f"{emp_mean_sus[i]:>9.5f} | {theo_var_rws[i]:>12.5f} | {emp_var_rws[i]:>9.5f} | "
            f"{theo_var_sus[i]:>12.5f} | {emp_var_sus[i]:>9.5f} | "
            f"[{sus_min[i]:>4d}, {sus_max[i]:>4d}] | [{floor_mp[i]:>2d},{ceil_mp[i]:>2d}]"
        )

    # Strict SUS minimum-spread invariant across every single trial
    assert np.all((counts_sus >= floor_mp) & (counts_sus <= ceil_mp)), (
        "SUS violated minimum spread invariant!"
    )

    # Means within 5 standard errors
    se_rws = np.sqrt(theo_var_rws / n_trials)
    se_sus = np.sqrt(theo_var_sus / n_trials)
    assert np.all(np.abs(emp_mean_rws - mp) <= 5.0 * se_rws + 1e-12)
    assert np.all(np.abs(emp_mean_sus - mp) <= 5.0 * se_sus + 1e-12)

    # Variances close to theoretical values
    assert np.allclose(emp_var_rws, theo_var_rws, rtol=0.03, atol=1e-3)
    assert np.allclose(emp_var_sus, theo_var_sus, rtol=0.03, atol=1e-3)
    print("[PASS] test_c5_empirical_moments")


def test_c3_zero_copies_best(n_trials: int = 100_000) -> None:
    """Part C3: P(n_best = 0) for mu=M=100, p_best=0.02 in RWS vs SUS."""
    mu = 100
    M = 100
    p_best = 0.02
    weights = np.full(mu, (1.0 - p_best) / (mu - 1), dtype=np.float64)
    weights[0] = p_best

    theo_rws = (1.0 - p_best) ** M
    theo_sus = 0.0  # M * p_best = 2.0 >= 1 => always 2 copies

    rng_rws = np.random.default_rng(2026)
    rng_sus = np.random.default_rng(2026)

    zero_rws = 0
    zero_sus = 0
    for _ in range(n_trials):
        if not np.any(select_rws(weights, M, rng_rws) == 0):
            zero_rws += 1
        if not np.any(select_sus(weights, M, rng_sus) == 0):
            zero_sus += 1

    emp_rws = zero_rws / n_trials
    emp_sus = zero_sus / n_trials

    print(f"\n=== Part C3 Empirical Verification (mu={mu}, M={M}, p_best={p_best}, n_trials={n_trials:,}) ===")
    print(f"RWS: empirical P(n_best=0) = {emp_rws:.6f} | theoretical = {theo_rws:.6f} | diff = {abs(emp_rws - theo_rws):.6f}")
    print(f"SUS: empirical P(n_best=0) = {emp_sus:.6f} | theoretical = {theo_sus:.6f} | diff = {abs(emp_sus - theo_sus):.6f}")

    assert abs(emp_rws - theo_rws) < 0.005
    assert emp_sus == 0.0
    print("[PASS] test_c3_zero_copies_best")


if __name__ == "__main__":
    test_edge_cases()
    test_c5_empirical_moments()
    test_c3_zero_copies_best()