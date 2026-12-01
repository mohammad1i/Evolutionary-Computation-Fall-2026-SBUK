from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def _run_module(module: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *extra_args]
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"<<< Finished {module} in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Reproduce all EC Homework 2 experiments, figures, and Word tables.")
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["C", "A", "B", "D", "tables"],
        choices=("C", "A", "B", "B_bonus", "D_h1", "D_main", "D_analyze", "D5", "D", "tables"),
        help="Components to run. 'D' expands to D_h1, D_main, D_analyze, D5.",
    )
    parser.add_argument("--n-seeds", type=int, default=30, help="Number of seeds (0..n-seeds-1).")
    parser.add_argument("--workers", type=int, default=default_workers, help="Worker processes for Part D.")
    parser.add_argument("--nq-crossover", type=str, default="uniform", choices=("one_point", "uniform"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--plots-only", action="store_true", help="Only regenerate Part D plots and Word tables.")
    args = parser.parse_args()

    out_str = str(args.out_dir)
    if args.plots_only:
        _run_module("experiments.analyze_part_d", ["--n-seeds", str(args.n_seeds), "--out-dir", out_str])
        _run_module("experiments.build_word_tables", ["--results-dir", out_str])
        return

    steps: list[str] = []
    for p in args.parts:
        if p == "D":
            steps.extend(["D_h1", "D_main", "D_analyze", "D5"])
        else:
            steps.append(p)
    steps = list(dict.fromkeys(steps))

    t_all = time.perf_counter()
    for step in steps:
        if step == "C":
            _run_module("experiments.run_part_c", ["--out-dir", out_str])
        elif step == "A":
            _run_module("experiments.run_part_a", ["--n-seeds", str(args.n_seeds), "--out-dir", out_str])
        elif step == "B":
            _run_module("experiments.run_part_b", ["--n-seeds", str(args.n_seeds), "--out-dir", out_str])
        elif step == "B_bonus":
            _run_module("experiments.run_part_b_bonus", ["--n-seeds", str(args.n_seeds), "--out-dir", out_str])
        elif step == "D_h1":
            _run_module(
                "experiments.run_h1_grid",
                ["--n-seeds", str(args.n_seeds), "--nq-crossover", args.nq_crossover, "--out-dir", out_str],
            )
        elif step == "D_main":
            _run_module(
                "experiments.run_part_d",
                [
                    "--n-seeds", str(args.n_seeds),
                    "--workers", str(args.workers),
                    "--nq-crossover", args.nq_crossover,
                    "--out-dir", out_str,
                ],
            )
        elif step == "D_analyze":
            _run_module("experiments.analyze_part_d", ["--n-seeds", str(args.n_seeds), "--out-dir", out_str])
        elif step == "D5":
            _run_module(
                "experiments.run_part_d5",
                [
                    "--n-seeds", str(args.n_seeds),
                    "--workers", str(args.workers),
                    "--nq-crossover", args.nq_crossover,
                    "--out-dir", out_str,
                ],
            )
        elif step == "tables":
            _run_module("experiments.build_word_tables", ["--results-dir", out_str])

    print(f"\nAll requested steps completed in {(time.perf_counter() - t_all) / 60.0:.2f} min.")


if __name__ == "__main__":
    main()