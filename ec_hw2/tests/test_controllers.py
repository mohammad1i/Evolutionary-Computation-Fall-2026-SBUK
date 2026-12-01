from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.controllers import (
    BETA_GRID,
    COMPUTATION_LEVELS,
    ConstantBetaController,
    LinearScheduleController,
    UCB1BetaController,
    boltzmann_weights_min,
)
from src.ga_real import ga_real
from src.selection import select_sus


def test_h1_and_h2_exact_schedules() -> None:
    h1 = ConstantBetaController(beta=2.0)
    h1.reset(g_max=200)
    for t in range(200):
        assert h1.select_beta(t) == 2.0
        h1.update(t, 10.0, 9.0)

    h2 = LinearScheduleController(beta_min=0.5, beta_max=4.0)
    h2.reset(g_max=200)
    betas = []
    for t in range(200):
        b = h2.select_beta(t)
        expected = 0.5 + (4.0 - 0.5) * (t / 200.0)
        assert np.isclose(b, expected, atol=1e-12)
        betas.append(b)
        h2.update(t, 10.0, 9.0)
    assert betas[0] == 0.5 and betas[-1] < 4.0 and np.all(np.diff(betas) > 0.0)
    print("[PASS] test_h1_and_h2_exact_schedules")


def test_g_ucb1_window_unpulled_and_normalisation() -> None:
    """Verify: (1) unpulled arms first, (2) strict 20-gen window, (3) normalisation & credit assignment."""
    g = UCB1BetaController(arms=BETA_GRID, window=20, normalize="window_max")
    g.reset(g_max=200)

    # First 6 generations must pull each arm in BETA_GRID exactly once
    pulled_init = []
    for t in range(len(BETA_GRID)):
        b = g.select_beta(t)
        pulled_init.append(b)
        # Give tiny positive reward ONLY to beta=2.0 (arm index 3)
        curr = 0.999 if b == 2.0 else 1.0
        g.update(t, 1.0, curr)
    assert tuple(pulled_init) == BETA_GRID

    # Because of window_max normalisation, beta=2.0 has norm_reward=1.0 while others have 0.0,
    # so at t=6 (all counts=1) beta=2.0 must be selected immediately!
    assert g.select_beta(6) == 2.0
    g.update(6, 1.0, 0.999)

    # Check strict sliding window expiration: keep feeding rewards for chosen arms until t=25
    # Once an arm drops out of the last 20 gens, it MUST be re-pulled immediately
    for t in range(7, 45):
        b = g.select_beta(t)
        curr = 0.999 if b == 2.0 else 1.0
        g.update(t, 1.0, curr)

    # Verify every 20-generation window contains all 6 arms at least once (forced refresh)
    hist_b = g._history.betas
    for end in range(20, len(hist_b) + 1):
        win_set = set(hist_b[end - 20 : end])
        assert win_set == set(BETA_GRID), f"Window [{end-20}:{end}] missed arms: {set(BETA_GRID) - win_set}"

    # Verify all-zero rewards window causes no NaN/ZeroDivisionError
    g_zero = UCB1BetaController(arms=BETA_GRID, window=20, normalize="window_max")
    g_zero.reset(g_max=50)
    for t in range(30):
        b = g_zero.select_beta(t)
        assert b in BETA_GRID
        g_zero.update(t, 5.0, 5.0)  # zero reward every gen

    print("[PASS] test_g_ucb1_window_unpulled_and_normalisation")


def test_controllers_on_sphere_and_plot_beta() -> None:
    """Run H1, H2, G on Sphere (n=10, S1, SUS, seed=0) and save beta_t plot."""
    lvl = COMPUTATION_LEVELS["S1"]
    controllers = [
        ConstantBetaController(beta=2.0, name="H1 (beta=2.0)"),
        LinearScheduleController(beta_min=0.5, beta_max=4.0, name="H2 (0.5 -> 4.0)"),
        UCB1BetaController(arms=BETA_GRID, window=20, name="G (SW-UCB1, W=20)"),
    ]

    records = []
    for ctrl in controllers:
        rec = ga_real(
            "sphere", select_sus, boltzmann_weights_min, beta_controller=ctrl,
            dim=10, mu=lvl.mu, g_max=lvl.g_max, max_evals=lvl.max_evals,
            seed=0, track_metrics=True, selector_name="SUS",
        )
        assert rec.n_gens == 200 and rec.history_beta.shape == (200,)
        assert rec.best_error < rec.history_best_error[0] * 0.05
        records.append(rec)
        print(
            f"  {rec.controller:<20} | final_err={rec.best_error:.3e} | "
            f"mean_beta={np.mean(rec.history_beta):.2f} | std_beta={np.std(rec.history_beta):.2f}"
        )

    # Fair initial population check across all three controllers
    assert records[0].history_best_error[0] == records[1].history_best_error[0] == records[2].history_best_error[0]

    # Plot beta_t trajectories
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    colors = ["#1b9e77", "#7570b3", "#d95f02"]
    gens = np.arange(200)

    for rec, col in zip(records, colors):
        ax1.plot(gens, rec.history_beta, label=rec.controller, color=col, linewidth=1.6, alpha=0.9)
        ax2.plot(np.arange(rec.history_best_error.size), np.maximum(rec.history_best_error, 1e-16),
                 label=rec.controller, color=col, linewidth=1.6)

    ax1.set_title("Controller $\\beta_t$ Trajectories (Sphere n=10, S1, SUS, seed=0)")
    ax1.set_xlabel("Generation $t$")
    ax1.set_ylabel("Selection Pressure $\\beta_t$")
    ax1.set_yticks(list(BETA_GRID))
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.set_yscale("log")
    ax2.set_title("Corresponding Convergence (1 run, seed=0)")
    ax2.set_xlabel("Generation $t$")
    ax2.set_ylabel("Best Error (log scale)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.tight_layout()
    out_path = fig_dir / "test_controllers_beta_trajectories.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    assert out_path.exists()
    print(f"[PASS] test_controllers_on_sphere_and_plot_beta (saved {out_path})")


if __name__ == "__main__":
    test_h1_and_h2_exact_schedules()
    test_g_ucb1_window_unpulled_and_normalisation()
    test_controllers_on_sphere_and_plot_beta()