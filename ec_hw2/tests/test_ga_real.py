from __future__ import annotations

import numpy as np

from src.benchmarks import BENCHMARKS
from src.ga_real import ga_real
from src.metrics import holm_adjust, wilcoxon_holm
from src.selection import boltzmann_weights, inverse_fitness_weights, select_rws, select_sus


class _DummyConstController:
    name = "const_2"

    def reset(self, g_max: int) -> None:
        self.updates = 0

    def select_beta(self, gen: int) -> float:
        return 2.0

    def update(self, gen: int, prev_best_cost: float, curr_best_cost: float) -> None:
        self.updates += 1


def test_fair_initial_population() -> None:
    """Same seed must produce identical generation-0 population across selectors & controllers."""
    r1 = ga_real("rastrigin", select_rws, inverse_fitness_weights, dim=10, g_max=5, seed=7)
    r2 = ga_real("rastrigin", select_sus, inverse_fitness_weights, dim=10, g_max=5, seed=7)
    ctrl = _DummyConstController()
    r3 = ga_real("rastrigin", select_sus, boltzmann_weights, beta_controller=ctrl, dim=10, g_max=5, seed=7)

    assert r1.history_best_error[0] == r2.history_best_error[0] == r3.history_best_error[0]
    assert r1.history_mean_error[0] == r2.history_mean_error[0] == r3.history_mean_error[0]
    assert ctrl.updates == 5
    print("[PASS] test_fair_initial_population")


def test_elitism_and_bounds() -> None:
    """With elitism=1, best error must never worsen and best solution stays in bounds."""
    for prob in ("sphere", "rosenbrock", "rastrigin", "ackley", "griewank"):
        lo, hi = BENCHMARKS[prob].bounds
        rec = ga_real(prob, select_sus, inverse_fitness_weights, dim=10, g_max=30, seed=3, track_metrics=True)
        diffs = np.diff(rec.history_best_error)
        assert np.all(diffs <= 1e-12), f"Elitism violated on {prob}"
        assert np.all((rec.best_solution >= lo) & (rec.best_solution <= hi))
        assert rec.history_diversity.shape == (31,)
        assert rec.history_selection_intensity.shape == (30,)
        assert np.all((rec.history_diversity >= 0.0) & (rec.history_diversity <= 1.0 + 1e-12))
    print("[PASS] test_elitism_and_bounds")


def test_stopping_criteria_and_eval_counts() -> None:
    """Verify exact evaluation counts for both generation_limit and evaluation_limit."""
    # Case 1: Generation limit active (100 + 200*99 = 19,900)
    r_gen = ga_real("sphere", select_sus, inverse_fitness_weights, dim=10, mu=100, g_max=200, max_evals=100_000, seed=0)
    assert r_gen.stop_reason == "generation_limit"
    assert r_gen.n_gens == 200
    assert r_gen.n_evals == 19_900
    assert r_gen.history_best_error.size == 201

    # Case 2: Evaluation limit active mid-generation (strictly respects max_evals)
    r_eval = ga_real("sphere", select_sus, inverse_fitness_weights, dim=10, mu=100, g_max=200, max_evals=550, seed=0)
    assert r_eval.stop_reason == "evaluation_limit"
    assert r_eval.n_evals == 550
    assert r_eval.n_gens < 200
    print("[PASS] test_stopping_criteria_and_eval_counts")


def test_convergence_smoke() -> None:
    """Sphere n=10 error must drop substantially over 200 generations."""
    rec = ga_real("sphere", select_sus, inverse_fitness_weights, dim=10, mu=100, g_max=200, seed=0)
    assert rec.best_error < rec.history_best_error[0] * 0.05
    print(f"[PASS] test_convergence_smoke (init={rec.history_best_error[0]:.3f} -> final={rec.best_error:.3e})")


def test_holm_and_wilcoxon() -> None:
    """Verify exact Holm-Bonferroni adjustment and Wilcoxon wrapper."""
    raw = np.array([0.01, 0.04, 0.03, 0.005])
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max=0.06)
    expected = np.array([0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm_adjust(raw), expected)

    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, size=30)
    b = rng.normal(3.0, 1.0, size=30)
    c = rng.normal(0.0, 1.0, size=30)
    res = wilcoxon_holm([("diff", a, b), ("same", a, c)])
    assert res[0]["significant"] is True and res[0]["p_holm"] < 0.001
    assert res[1]["significant"] is False
    print("[PASS] test_holm_and_wilcoxon")


if __name__ == "__main__":
    test_fair_initial_population()
    test_elitism_and_bounds()
    test_stopping_criteria_and_eval_counts()
    test_convergence_smoke()
    test_holm_and_wilcoxon()