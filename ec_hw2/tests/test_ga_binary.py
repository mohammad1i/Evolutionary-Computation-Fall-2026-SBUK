from __future__ import annotations

import numpy as np

from src.ga_binary import (
    bits_per_queen,
    decode_nqueens,
    ga_binary,
    gray_to_binary_int,
    nqueens_conflicts,
    nqueens_fitness,
)
from src.metrics import hamming_diversity
from src.selection import boltzmann_weights, select_rws, select_sus


def _bruteforce_conflicts(cols: np.ndarray) -> int:
    """Reference O(N^2) pairwise conflict counter."""
    N = len(cols)
    count = 0
    for i in range(N):
        for j in range(i + 1, N):
            if cols[i] == cols[j] or abs(int(cols[i]) - int(cols[j])) == (j - i):
                count += 1
    return count


def _bruteforce_hamming_div(pop: np.ndarray) -> float:
    mu, L = pop.shape
    total = 0.0
    pairs = 0
    for i in range(mu):
        for j in range(i + 1, mu):
            total += float(np.sum(pop[i] != pop[j])) / float(L)
            pairs += 1
    return total / pairs


def test_conflicts_o_n_vs_bruteforce() -> None:
    """Vectorized O(N) conflict counter must match O(N^2) reference exactly."""
    # Known valid 8-Queens solution: 0 conflicts
    sol8 = np.array([0, 4, 7, 5, 2, 6, 1, 3], dtype=np.int64)
    assert nqueens_conflicts(sol8, 8) == 0

    # All queens in column 0: C(N, 2) conflicts
    assert nqueens_conflicts(np.zeros(8, dtype=np.int64), 8) == 28

    # All queens on main diagonal (0, 1, ..., N-1): C(N, 2) conflicts
    assert nqueens_conflicts(np.arange(12, dtype=np.int64), 12) == 66

    rng = np.random.default_rng(2026)
    for N in (8, 12, 16, 32):
        pop_cols = rng.integers(0, N, size=(40, N), dtype=np.int64)
        vec = nqueens_conflicts(pop_cols, N)
        ref = np.array([_bruteforce_conflicts(pop_cols[i]) for i in range(40)], dtype=np.int64)
        assert np.array_equal(vec, ref), f"Conflict mismatch on N={N}"
    print("[PASS] test_conflicts_o_n_vs_bruteforce")


def test_repair_rule_n12_and_gray_coding() -> None:
    """Verify modulo-N repair for N=12 (b=4, values 12..15 -> 0..3) and Gray bijection."""
    assert bits_per_queen(8) == 3 and bits_per_queen(12) == 4 and bits_per_queen(32) == 5

    # Construct an N=12 chromosome with raw 4-bit codes 0..11 and check 12..15 wrap to 0..3
    raw_vals = np.array([12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11], dtype=np.int64)
    bits = ((raw_vals[:, None] >> np.arange(3, -1, -1)) & 1).astype(np.uint8).ravel()
    decoded = decode_nqueens(bits, 12, encoding="binary")
    assert np.array_equal(decoded, raw_vals % 12)
    assert np.all((decoded >= 0) & (decoded < 12))

    # Gray code bijection on 4 bits: adjacent integers differ by 1 bit
    for n_bits in (3, 4, 5):
        ints = np.arange(1 << n_bits, dtype=np.int64)
        grays = ints ^ (ints >> 1)
        back = gray_to_binary_int(grays, n_bits)
        assert np.array_equal(back, ints)
    print("[PASS] test_repair_rule_n12_and_gray_coding")


def test_hamming_diversity_o_mu_l() -> None:
    rng = np.random.default_rng(7)
    pop = rng.integers(0, 2, size=(25, 48), dtype=np.uint8)
    assert np.isclose(hamming_diversity(pop), _bruteforce_hamming_div(pop), atol=1e-12)
    assert hamming_diversity(np.zeros((10, 24), dtype=np.uint8)) == 0.0
    print("[PASS] test_hamming_diversity_o_mu_l")


def test_ga_binary_fairness_elitism_and_stopping() -> None:
    """Same seed -> identical gen-0 pop; elitism monotone; solution_found stops early."""
    r1 = ga_binary(12, select_rws, crossover_type="one_point", g_max=15, seed=5)
    r2 = ga_binary(12, select_sus, crossover_type="uniform", g_max=15, seed=5)
    assert r1.history_best_error[0] == r2.history_best_error[0]
    assert r1.history_mean_error[0] == r2.history_mean_error[0]
    assert np.all(np.diff(r1.history_best_error) <= 0.0)
    assert np.all(np.diff(r2.history_best_error) <= 0.0)

    # Verify N=8 finds an exact solution within reasonable runs
    solved = False
    for s in range(10):
        rec = ga_binary(8, select_sus, crossover_type="uniform", g_max=200, seed=s)
        if rec.stop_reason == "solution_found":
            assert rec.best_error == 0.0
            assert nqueens_conflicts(rec.best_solution, 8) == 0
            assert rec.n_gens <= 200 and rec.n_evals <= 200_000
            solved = True
            break
    assert solved, "Expected at least one N=8 solution within 10 seeds."

    # Verify eval limit respected
    r_lim = ga_binary(32, select_sus, g_max=200, max_evals=350, seed=0)
    assert r_lim.stop_reason == "evaluation_limit" and r_lim.n_evals == 350

    # Verify Part D Boltzmann interface compatibility
    class _FixedBeta:
        name = "fixed_2"
        def reset(self, g_max: int) -> None: ...
        def select_beta(self, gen: int) -> float: return 2.0
        def update(self, gen: int, prev_best_cost: float, curr_best_cost: float) -> None: ...

    r_d = ga_binary(16, select_sus, weight_fn=boltzmann_weights, beta_controller=_FixedBeta(), g_max=10, seed=0)
    assert r_d.history_beta.shape == (r_d.n_gens,)
    print("[PASS] test_ga_binary_fairness_elitism_and_stopping")


if __name__ == "__main__":
    test_conflicts_o_n_vs_bruteforce()
    test_repair_rule_n12_and_gray_coding()
    test_hamming_diversity_o_mu_l()
    test_ga_binary_fairness_elitism_and_stopping()