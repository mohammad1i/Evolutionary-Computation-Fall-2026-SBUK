from __future__ import annotations

import json
from pathlib import Path
import tempfile

from experiments.analyze_part_d import generate_d2, generate_d3, generate_d4
from experiments.run_part_d import (
    ALL_CONTROLLERS,
    ALL_PROBLEMS,
    ALL_SELECTORS,
    beta_to_ctrl_name,
    checkpoint_file,
    run_batch,
)
from src.controllers import BETA_GRID, ComputationLevel


def test_multiprocessing_checkpoint_and_analysis_smoke() -> None:
    """End-to-end smoke test: parallel run, zero re-runs on resume, and D2/D3/D4 generation."""
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        # Tiny computation levels for a 3-second end-to-end verification
        tiny_levels = {
            "S1": ComputationLevel(name="S1", mu=12, g_max=5, approx_evals=60),
            "S2": ComputationLevel(name="S2", mu=20, g_max=5, approx_evals=100),
            "S3": ComputationLevel(name="S3", mu=30, g_max=5, approx_evals=150),
        }
        probs = ["rastrigin", "nqueens_32"]
        lvls = ["S1", "S2", "S3"]
        sels = list(ALL_SELECTORS)
        ctrls = list(ALL_CONTROLLERS)
        seeds = [0, 1]

        # 1. First run with 2 workers executes all tasks
        stats1 = run_batch(
            problems=probs, levels=lvls, selectors=sels, controllers=ctrls,
            seeds=seeds, out_dir=out_dir, workers=2, nq_crossover="uniform",
            level_overrides=tiny_levels, quiet=True,
        )
        expected_total = len(probs) * len(lvls) * len(sels) * len(ctrls) * len(seeds)
        assert stats1 == {"total": expected_total, "skipped": 0, "executed": expected_total}

        # 2. Second run skips 100% of checkpoints (zero re-execution)
        stats2 = run_batch(
            problems=probs, levels=lvls, selectors=sels, controllers=ctrls,
            seeds=seeds, out_dir=out_dir, workers=2, nq_crossover="uniform",
            level_overrides=tiny_levels, quiet=True,
        )
        assert stats2 == {"total": expected_total, "skipped": expected_total, "executed": 0}

        # 3. Verify H1 is NOT stored as a separate folder; it aliases fixed_{beta*_S1}
        tbl_dir = out_dir / "tables"
        tbl_dir.mkdir(parents=True, exist_ok=True)
        with (tbl_dir / "part_d_h1_best_betas.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "level": "S1",
                    "n_seeds": 2,
                    "nq_crossover": "uniform",
                    "beta_star_S1": {
                        "rastrigin": {"RWS": 8.0, "SUS": 4.0},
                        "nqueens_32": {"RWS": 4.0, "SUS": 1.0},
                    },
                },
                f,
            )
        assert not (out_dir / "part_d" / "checkpoints" / "rastrigin" / "S1" / "RWS" / "H1").exists()
        assert checkpoint_file(out_dir, "rastrigin", "S1", "RWS", beta_to_ctrl_name(8.0), 0).exists()

        # 4. Run D2, D3, D4 analysis & plot generation from checkpoints
        generate_d2(out_dir, probs, seeds, level="S1")
        generate_d3(out_dir, probs, lvls, seeds)
        generate_d4(out_dir, probs, lvls, seeds)

        for rel in (
            "tables/part_d_d2_decomposition.csv",
            "tables/part_d_d3_opt_beta.csv",
            "tables/part_d_d4_controllers_summary.csv",
            "tables/part_d_d4_wilcoxon_controllers.csv",
            "tables/part_d_d4_wilcoxon_selectors.csv",
            "figures/part_d_d2_intensity.png",
            "figures/part_d_d2_diversity.png",
            "figures/part_d_d3_heatmaps.png",
            "figures/part_d_d4_bitter_lesson.png",
        ):
            assert (out_dir / rel).exists(), f"Missing output: {rel}"

    print("[PASS] test_multiprocessing_checkpoint_and_analysis_smoke")


if __name__ == "__main__":
    test_multiprocessing_checkpoint_and_analysis_smoke()