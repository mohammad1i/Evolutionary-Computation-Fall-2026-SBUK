from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile

from experiments.analyze_part_d import generate_d4
from experiments.run_part_d import ALL_CONTROLLERS, ALL_SELECTORS, run_batch
from experiments.run_part_d5 import run_d5
from src.controllers import ComputationLevel


def test_part_d5_end_to_end() -> None:
    """Verify D5 reuses S3 and S2(r=0) checkpoints, computes 5-restart min, and writes outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        tiny_levels = {
            "S1": ComputationLevel(name="S1", mu=12, g_max=4, approx_evals=48),
            "S2": ComputationLevel(name="S2", mu=20, g_max=4, approx_evals=80),
            "S3": ComputationLevel(name="S3", mu=30, g_max=4, approx_evals=120),
        }
        probs = ["rastrigin", "nqueens_32"]
        seeds = [0, 1]

        # Seed S1/S2/S3 checkpoints and D4 summary first
        run_batch(
            problems=probs, levels=["S1", "S2", "S3"], selectors=list(ALL_SELECTORS),
            controllers=list(ALL_CONTROLLERS), seeds=seeds, out_dir=out_dir,
            workers=2, nq_crossover="uniform", level_overrides=tiny_levels, quiet=True,
        )
        tbl_dir = out_dir / "tables"
        tbl_dir.mkdir(parents=True, exist_ok=True)
        with (tbl_dir / "part_d_h1_best_betas.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "level": "S1", "n_seeds": 2, "nq_crossover": "uniform",
                    "beta_star_S1": {
                        "rastrigin": {"RWS": 8.0, "SUS": 4.0},
                        "nqueens_32": {"RWS": 4.0, "SUS": 1.0},
                    },
                },
                f,
            )
        generate_d4(out_dir, probs, ["S1", "S2", "S3"], seeds)

        # First D5 run: per (prob, role=2, seed=2) -> 1 (S3 reused) + 1 (S2 r=0 reused) + 4 new restarts
        # Total slots = 2 probs * 2 roles * 2 seeds * (1 + 5) = 48; reused = 16; executed = 32
        stats1 = run_d5(
            problems=probs, seeds=seeds, n_restarts=5, mode="best_config",
            selectors=None, workers=2, out_dir=out_dir, nq_crossover="uniform",
            level_overrides=tiny_levels, quiet=True,
        )
        assert stats1 == {"total": 48, "skipped": 16, "executed": 32}, f"Unexpected stats1: {stats1}"

        # Second D5 run skips 100%
        stats2 = run_d5(
            problems=probs, seeds=seeds, n_restarts=5, mode="best_config",
            selectors=None, workers=2, out_dir=out_dir, nq_crossover="uniform",
            level_overrides=tiny_levels, quiet=True,
        )
        assert stats2 == {"total": 48, "skipped": 48, "executed": 0}, f"Unexpected stats2: {stats2}"

        # Verify summary CSV, Wilcoxon CSV, and figure exist and have expected row counts
        summary_csv = out_dir / "tables" / "part_d_d5_summary.csv"
        wilcoxon_csv = out_dir / "tables" / "part_d_d5_wilcoxon.csv"
        fig_png = out_dir / "figures" / "part_d_d5_restarts.png"
        assert summary_csv.exists() and wilcoxon_csv.exists() and fig_png.exists()

        with summary_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 8  # 2 probs * 2 roles * 2 schemes

    print("[PASS] test_part_d5_end_to_end")


if __name__ == "__main__":
    test_part_d5_end_to_end()