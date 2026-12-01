from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

from src.controllers import (
    BETA_GRID,
    COMPUTATION_LEVELS,
    ConstantBetaController,
    boltzmann_weights_min,
)
from src.ga_binary import ga_binary
from src.ga_real import RunRecord, ga_real
from src.metrics import summarize_errors
from src.selection import select_rws, select_sus

PART_D_PROBLEMS: tuple[str, ...] = ("rastrigin", "ackley", "rosenbrock", "nqueens_32")
SELECTORS = (("RWS", select_rws), ("SUS", select_sus))


def run_single_part_d(
    problem: str,
    sel_name: str,
    sel_fn,
    controller,
    level_name: str,
    seed: int,
    nq_crossover: str = "uniform",
    track_metrics: bool = False,
) -> RunRecord:
    lvl = COMPUTATION_LEVELS[level_name]
    if problem == "nqueens_32":
        return ga_binary(
            N=32,
            selection_fn=sel_fn,
            weight_fn=boltzmann_weights_min,
            beta_controller=controller,
            crossover_type=nq_crossover,
            encoding="binary",
            mu=lvl.mu,
            g_max=lvl.g_max,
            max_evals=lvl.max_evals,
            seed=seed,
            track_metrics=track_metrics,
            selector_name=sel_name,
        )
    return ga_real(
        problem=problem,
        selection_fn=sel_fn,
        weight_fn=boltzmann_weights_min,
        beta_controller=controller,
        dim=10,
        mu=lvl.mu,
        g_max=lvl.g_max,
        max_evals=lvl.max_evals,
        seed=seed,
        track_metrics=track_metrics,
        selector_name=sel_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="H1 grid search on S1 (Part D).")
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument(
        "--nq-crossover",
        type=str,
        default="uniform",
        choices=("one_point", "uniform"),
        help="Fixed crossover for N-Queens N=32 throughout Part D.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    raw_dir = args.out_dir / "raw"
    tbl_dir = args.out_dir / "tables"
    for d in (raw_dir, tbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.n_seeds))
    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    best_betas: dict[str, dict[str, float]] = {}

    t0 = time.perf_counter()
    print(f"Running H1 grid search on S1 (mu=100, G_max=200, {args.n_seeds} seeds, nq_crossover={args.nq_crossover})...")

    for prob in PART_D_PROBLEMS:
        best_betas[prob] = {}
        succ_tol = 0.5 if prob == "nqueens_32" else 1e-4

        for sel_name, sel_fn in SELECTORS:
            candidates: list[tuple[tuple[float, float, float, float], float, dict[str, float]]] = []
            for beta in BETA_GRID:
                ctrl = ConstantBetaController(beta=beta, name=f"fixed_{beta}")
                errs = np.empty(len(seeds), dtype=np.float64)
                for idx, seed in enumerate(seeds):
                    rec = run_single_part_d(
                        prob, sel_name, sel_fn, ctrl, "S1", seed,
                        nq_crossover=args.nq_crossover, track_metrics=False,
                    )
                    errs[idx] = rec.best_error
                    raw_rows.append(
                        {
                            "problem": prob,
                            "selector": sel_name,
                            "level": "S1",
                            "beta": beta,
                            "seed": seed,
                            "best_error": rec.best_error,
                            "stop_reason": rec.stop_reason,
                            "n_evals": rec.n_evals,
                            "n_gens": rec.n_gens,
                        }
                    )
                stats = summarize_errors(errs, success_tol=succ_tol)
                summary_rows.append(
                    {
                        "problem": prob,
                        "selector": sel_name,
                        "level": "S1",
                        "beta": beta,
                        **stats,
                    }
                )
                # Primary criterion: lowest median error; tie-breakers: higher success, lower mean, lower IQR
                key = (stats["median"], -stats["success_rate"], stats["mean"], stats["iqr"])
                candidates.append((key, beta, stats))

            candidates.sort(key=lambda x: x[0])
            best_beta = candidates[0][1]
            best_betas[prob][sel_name] = best_beta

    elapsed = time.perf_counter() - t0
    print(f"Completed {len(raw_rows)} runs in {elapsed:.2f}s.\n")

    # Save raw CSV, summary CSV, and best-beta JSON
    with (raw_dir / "part_d_h1_grid_runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    with (tbl_dir / "part_d_h1_grid_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    meta_out = {
        "level": "S1",
        "n_seeds": args.n_seeds,
        "nq_crossover": args.nq_crossover,
        "beta_star_S1": best_betas,
    }
    with (tbl_dir / "part_d_h1_best_betas.json").open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    # Print formatted table
    print("=== H1 Grid Search on S1: Median Final Error (IQR) & Selected beta*_S1 ===")
    header = f"{'Problem':<11} | {'Sel':<3} | " + " | ".join(f"b={b:<4g}" for b in BETA_GRID) + " | beta*_S1"
    print(header)
    print("-" * len(header))
    lookup = {(r["problem"], r["selector"], r["beta"]): r for r in summary_rows}
    for prob in PART_D_PROBLEMS:
        for sel_name, _ in SELECTORS:
            cells = []
            for b in BETA_GRID:
                med = float(lookup[(prob, sel_name, b)]["median"])
                cells.append(f"{med:6.2f}" if prob == "nqueens_32" else f"{med:6.1e}")
            b_star = best_betas[prob][sel_name]
            print(f"{prob:<11} | {sel_name:<3} | " + " | ".join(cells) + f" | {b_star:g}")

    print(f"\nSaved H1 grid results & best betas to: {(tbl_dir / 'part_d_h1_best_betas.json').resolve()}")


if __name__ == "__main__":
    main()