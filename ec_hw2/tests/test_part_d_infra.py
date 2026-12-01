from __future__ import annotations

import numpy as np

from src.controllers import (
    BETA_GRID,
    COMPUTATION_LEVELS,
    BetaController,
    ControllerHistory,
    boltzmann_weights_min,
    boltzmann_weights_nqueens,
)
from src.ga_binary import ga_binary
from src.ga_real import ga_real
from src.metrics import selection_intensity, takeover_time
from src.selection import select_rws, select_sus


class _SmokeConstantController(BetaController):
    def __init__(self, beta: float) -> None:
        super().__init__(name=f"smoke_{beta}")
        self.beta = float(beta)

    def next_beta(self, t: int, history: ControllerHistory) -> float:
        return self.beta


def test_boltzmann_nqueens_sign_and_invariance() -> None:
    """Verify Eq. (1) sign reversal for N-Queens and exact shift/scale invariance."""
    N = 32
    phi_opt = N * (N - 1) // 2
    rng = np.random.default_rng(123)
    attacks = rng.integers(0, 40, size=100).astype(np.float64)
    phi = phi_opt - attacks

    for beta in (0.0, 0.5, 2.0, 8.0):
        w_min, z_min = boltzmann_weights_min(attacks, beta)
        w_nq, z_nq = boltzmann_weights_nqueens(phi, beta)
        assert np.allclose(z_min, z_nq, atol=1e-12)
        assert np.allclose(w_min / w_min.sum(), w_nq / w_nq.sum(), atol=1e-12)

    # Shift & scale invariance
    costs = rng.normal(10.0, 3.0, size=100)
    w1, z1 = boltzmann_weights_min(costs, beta=3.0)
    w2, z2 = boltzmann_weights_min(250.0 * costs - 999.0, beta=3.0)
    assert np.allclose(z1, z2, atol=1e-11)
    assert np.allclose(w1 / w1.sum(), w2 / w2.sum(), atol=1e-11)
    print("[PASS] test_boltzmann_nqueens_sign_and_invariance")


def test_beta_zero_is_uniform() -> None:
    """beta = 0 must produce uniform weights, E[I(t)] = 0, and exact 1-copy SUS."""
    rng = np.random.default_rng(0)
    costs = rng.exponential(scale=5.0, size=100)
    w, z = boltzmann_weights_min(costs, beta=0.0)
    assert np.allclose(w, 1.0)

    # SUS with M=mu and uniform weights gives every individual exactly 1 copy -> I(t) == 0
    idx_sus = select_sus(w, 100, rng)
    assert np.array_equal(np.sort(idx_sus), np.arange(100))
    assert abs(selection_intensity(z, idx_sus)) < 1e-12

    # RWS with beta=0 has mean I(t) ≈ 0 and uniform frequencies
    n_trials = 20_000
    intensities = np.empty(n_trials)
    counts = np.zeros(100, dtype=np.int64)
    for k in range(n_trials):
        idx = select_rws(w, 100, rng)
        intensities[k] = selection_intensity(z, idx)
        counts += np.bincount(idx, minlength=100)
    assert abs(float(np.mean(intensities))) < 0.01
    emp_p = counts / float(n_trials * 100)
    assert np.all(np.abs(emp_p - 0.01) < 0.0015)
    print("[PASS] test_beta_zero_is_uniform")


def test_beta_large_approaches_truncation() -> None:
    """Large beta must concentrate almost all selection mass on the single best individual."""
    rng = np.random.default_rng(7)
    costs = np.linspace(0.0, 10.0, 100)
    # On linspace(0, 10, 100), dz_01 ≈ 0.0346; beta=1500 gives exp(-beta*dz_01) ≈ 2.6e-23
    w, z = boltzmann_weights_min(costs, beta=1500.0)
    assert np.all(np.isfinite(w))

    expected_trunc_I = float(np.mean(z) - np.min(z))
    for fn in (select_rws, select_sus):
        idx = fn(w, 100, rng)
        frac_best = float(np.mean(idx == 0))
        I_val = selection_intensity(z, idx)
        assert frac_best == 1.0, f"Expected full truncation, got frac_best={frac_best}"
        assert np.isclose(I_val, expected_trunc_I, atol=1e-12)

    # Also verify monotonic approach to truncation as beta grows
    p_best_vals = []
    for beta in (1.0, 10.0, 100.0, 1500.0):
        wb, _ = boltzmann_weights_min(costs, beta=beta)
        p_best_vals.append(float(wb[0] / np.sum(wb)))
    assert all(p_best_vals[i] < p_best_vals[i + 1] for i in range(len(p_best_vals) - 1))

    # Takeover in 1 generation at large beta
    tk = takeover_time(100, beta=1500.0, selector_fn=select_sus, rng=rng)
    assert tk.took_over and tk.generations == 1
    print("[PASS] test_beta_large_approaches_truncation")


def test_selection_intensity_rws_vs_sus(n_trials: int = 20_000) -> None:
    """For fixed beta, RWS and SUS must share the same mean I(t), with Var_RWS > Var_SUS."""
    rng_pop = np.random.default_rng(42)
    costs = rng_pop.normal(50.0, 10.0, size=100)
    mu = costs.size

    print(f"\n=== Part D Infra Check: Selection Intensity I(t) (mu={mu}, n_trials={n_trials:,}) ===")
    print(f"{'beta':>5} | {'Theo E[I]':>10} | {'RWS Mean':>10} | {'SUS Mean':>10} | {'RWS Std':>9} | {'SUS Std':>9}")
    print("-" * 68)

    for beta in (0.5, 1.0, 4.0):
        w, z = boltzmann_weights_min(costs, beta)
        p = w / np.sum(w)
        theo_I = float(np.mean(z) - np.sum(p * z))

        rng_r = np.random.default_rng(2026)
        rng_s = np.random.default_rng(2026)
        I_rws = np.empty(n_trials)
        I_sus = np.empty(n_trials)
        for k in range(n_trials):
            I_rws[k] = selection_intensity(z, select_rws(w, mu, rng_r))
            I_sus[k] = selection_intensity(z, select_sus(w, mu, rng_s))

        m_r, s_r = float(np.mean(I_rws)), float(np.std(I_rws, ddof=1))
        m_s, s_s = float(np.mean(I_sus)), float(np.std(I_sus, ddof=1))
        print(f"{beta:>5.2f} | {theo_I:>10.5f} | {m_r:>10.5f} | {m_s:>10.5f} | {s_r:>9.5f} | {s_s:>9.5f}")

        assert abs(m_r - theo_I) < 0.01
        assert abs(m_s - theo_I) < 0.01
        assert abs(m_r - m_s) < 0.01
        assert s_r > s_s, f"Expected RWS std > SUS std at beta={beta}"

    print("[PASS] test_selection_intensity_rws_vs_sus")


def test_takeover_levels_and_ga_adapter() -> None:
    """Verify takeover scaling, S1/S2/S3 budgets, and adapter compatibility with Part A & B."""
    # 1. Computation levels match Step 1 verified budgets
    assert COMPUTATION_LEVELS["S1"].mu == 100 and COMPUTATION_LEVELS["S1"].max_evals == 19_900
    assert COMPUTATION_LEVELS["S2"].mu == 500 and COMPUTATION_LEVELS["S2"].max_evals == 100_300
    assert COMPUTATION_LEVELS["S3"].mu == 2500 and COMPUTATION_LEVELS["S3"].max_evals == 502_300
    assert BETA_GRID == (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

    # 2. Takeover time shrinks as beta increases (SUS)
    rng = np.random.default_rng(99)
    t_low = np.mean([takeover_time(100, 0.5, select_sus, rng).generations for _ in range(30)])
    t_mid = np.mean([takeover_time(100, 2.0, select_sus, rng).generations for _ in range(30)])
    t_high = np.mean([takeover_time(100, 8.0, select_sus, rng).generations for _ in range(30)])
    assert t_low > t_mid > t_high >= 1.0
    print(f"Takeover mean gens (SUS, mu=100): beta=0.5 -> {t_low:.1f}, beta=2.0 -> {t_mid:.1f}, beta=8.0 -> {t_high:.1f}")

    # 3. Seamless integration of BetaController(next_beta) with untouched ga_real & ga_binary
    lvl = COMPUTATION_LEVELS["S1"]
    ctrl_r = _SmokeConstantController(beta=2.0)
    rec_r = ga_real(
        "rastrigin", select_sus, boltzmann_weights_min, beta_controller=ctrl_r,
        dim=10, mu=lvl.mu, g_max=lvl.g_max, max_evals=lvl.max_evals, seed=0, track_metrics=True,
    )
    assert rec_r.stop_reason == "generation_limit" and rec_r.n_evals == 19_900
    assert len(ctrl_r._history.rewards) == 200 and rec_r.history_beta.shape == (200,)

    ctrl_b = _SmokeConstantController(beta=2.0)
    rec_b = ga_binary(
        32, select_sus, boltzmann_weights_min, beta_controller=ctrl_b,
        crossover_type="uniform", mu=lvl.mu, g_max=10, max_evals=lvl.max_evals, seed=0, track_metrics=True,
    )
    assert len(ctrl_b._history.rewards) == rec_b.n_gens
    assert rec_b.history_selection_intensity.shape == (rec_b.n_gens,)
    print("[PASS] test_takeover_levels_and_ga_adapter")


if __name__ == "__main__":
    test_boltzmann_nqueens_sign_and_invariance()
    test_beta_zero_is_uniform()
    test_beta_large_approaches_truncation()
    test_selection_intensity_rws_vs_sus()
    test_takeover_levels_and_ga_adapter()