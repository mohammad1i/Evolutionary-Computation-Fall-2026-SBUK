from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.benchmarks import BENCHMARKS
from src.ga_real import RunRecord, ga_real
from src.metrics import summarize_errors, wilcoxon_holm
from src.selection import inverse_fitness_weights, select_rws, select_sus

MANDATORY_CONFIGS: list[tuple[str, int]] = [
    ("sphere", 10),
    ("rosenbrock", 10),
    ("rastrigin", 10),
    ("ackley", 10),
    ("sphere", 30),
    ("rastrigin", 30),
]

OPTIONAL_CONFIGS: list[tuple[str, int]] = [
    ("rosenbrock", 30),
    ("ackley", 30),
]

BONUS_CONFIGS: list[tuple[str, int]] = [
    ("griewank", 10),
    ("griewank", 30),
]

SELECTORS = [
    ("RWS", select_rws),
    ("SUS", select_sus),
]


def run_experiments(
    configs: list[tuple[str, int]],
    seeds: list[int],
    mu: int = 100,
    g_max: int = 200,
    eta_c: float = 15.0,
) -> list[RunRecord]:
    records: list[RunRecord] = []
    for prob, dim in configs:
        max_evals = 10_000 * dim
        for sel_name, sel_fn in SELECTORS:
            for seed in seeds:
                rec = ga_real(
                    problem=prob,
                    selection_fn=sel_fn,
                    weight_fn=inverse_fitness_weights,
                    beta_controller=None,
                    dim=dim,
                    mu=mu,
                    g_max=g_max,
                    max_evals=max_evals,
                    seed=seed,
                    eta_c=eta_c,
                    selector_name=sel_name,
                )
                records.append(rec)
    return records


def save_outputs(
    records: list[RunRecord],
    configs: list[tuple[str, int]],
    out_dir: Path,
    n_seeds: int,
) -> None:
    raw_dir = out_dir / "raw"
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    for d in (raw_dir, tbl_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Raw CSV (one row per run) & Raw JSON (includes generation histories)
    csv_path = raw_dir / "part_a_runs.csv"
    fieldnames = [
        "problem", "dim", "selector", "controller", "mu", "seed",
        "best_error", "stop_reason", "n_evals", "n_gens", "success",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_summary_dict())

    json_path = raw_dir / "part_a_raw.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump([rec.to_json_dict() for rec in records], f)

    # Group records by (problem, dim, selector)
    grouped: dict[tuple[str, int, str], list[RunRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.problem, rec.dim, rec.selector), []).append(rec)

    # 2. Summary statistics table
    summary_rows: list[dict[str, object]] = []
    print("\n=== Part A Summary Table (Final Error, 30 seeds) ===")
    header = (
        f"{'Problem':<11} | {'n':>2} | {'Sel':<3} | {'Best':>10} | {'Median':>10} | "
        f"{'IQR':>10} | {'Mean +/- Std':>21} | {'Worst':>10} | {'Succ%':>6} | {'Stop (G/E)':>10}"
    )
    print(header)
    print("-" * len(header))

    for prob, dim in configs:
        for sel_name, _ in SELECTORS:
            recs = grouped[(prob, dim, sel_name)]
            errs = np.array([r.best_error for r in recs], dtype=np.float64)
            stats = summarize_errors(errs, success_tol=1e-4)
            n_gen_stop = sum(1 for r in recs if r.stop_reason == "generation_limit")
            n_eval_stop = sum(1 for r in recs if r.stop_reason == "evaluation_limit")
            mean_evals = float(np.mean([r.n_evals for r in recs]))

            row = {
                "problem": prob,
                "dim": dim,
                "selector": sel_name,
                **stats,
                "mean_evals": mean_evals,
                "stop_gen": n_gen_stop,
                "stop_eval": n_eval_stop,
            }
            summary_rows.append(row)
            print(
                f"{BENCHMARKS[prob].name:<11} | {dim:>2} | {sel_name:<3} | "
                f"{stats['best']:>10.3e} | {stats['median']:>10.3e} | {stats['iqr']:>10.3e} | "
                f"{stats['mean']:>9.3e} +/- {stats['std']:>9.2e} | {stats['worst']:>10.3e} | "
                f"{100.0 * stats['success_rate']:>5.1f}% | {n_gen_stop:>4d}/{n_eval_stop:<5d}"
            )

    with (tbl_dir / "part_a_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 3. Wilcoxon rank-sum test with Holm correction (RWS vs SUS)
    comparisons = []
    for prob, dim in configs:
        rws_err = np.array([r.best_error for r in grouped[(prob, dim, "RWS")]])
        sus_err = np.array([r.best_error for r in grouped[(prob, dim, "SUS")]])
        comparisons.append((f"{BENCHMARKS[prob].name} (n={dim})", rws_err, sus_err))

    wilcoxon_rows = wilcoxon_holm(comparisons, alpha=0.05)
    print("\n=== Part A Wilcoxon Rank-Sum Test (RWS vs SUS, Holm-corrected, alpha=0.05) ===")
    w_header = f"{'Config':<20} | {'Med RWS':>10} | {'Med SUS':>10} | {'Z-stat':>8} | {'p_raw':>10} | {'p_holm':>10} | {'Sig?':>5} | {'Better':>6}"
    print(w_header)
    print("-" * len(w_header))
    for w in wilcoxon_rows:
        better = "SUS" if w["median_sus" if "median_sus" in w else "median_b"] < w["median_a"] else "RWS"
        if not w["significant"]:
            better = "tie"
        w["better"] = better
        print(
            f"{w['label']:<20} | {w['median_a']:>10.3e} | {w['median_b']:>10.3e} | "
            f"{w['statistic']:>8.3f} | {w['p_raw']:>10.3e} | {w['p_holm']:>10.3e} | "
            f"{str(w['significant']):>5} | {better:>6}"
        )

    with (tbl_dir / "part_a_wilcoxon.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(wilcoxon_rows[0].keys()))
        writer.writeheader()
        writer.writerows(wilcoxon_rows)

    # 4. Median convergence curves (log error vs generation) with IQR bands
    n_cfg = len(configs)
    ncols = 3 if n_cfg >= 6 else min(n_cfg, 2)
    nrows = (n_cfg + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), squeeze=False)
    colors = {"RWS": "#d95f02", "SUS": "#1b9e77"}

    for idx, (prob, dim) in enumerate(configs):
        ax = axes[idx // ncols][idx % ncols]
        for sel_name, _ in SELECTORS:
            recs = grouped[(prob, dim, sel_name)]
            mat = np.vstack([r.history_best_error for r in recs])
            mat_safe = np.maximum(mat, 1e-16)
            gens = np.arange(mat.shape[1])
            q25, med, q75 = np.percentile(mat_safe, [25.0, 50.0, 75.0], axis=0)
            ax.plot(gens, med, label=sel_name, color=colors[sel_name], linewidth=1.8)
            ax.fill_between(gens, q25, q75, color=colors[sel_name], alpha=0.20)
        ax.set_yscale("log")
        ax.set_title(f"{BENCHMARKS[prob].name} (n={dim})")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best Error (log scale)")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)

    for idx in range(n_cfg, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(
        f"Part A: Real-Coded GA Convergence — Median & IQR ({n_seeds} runs, seeds 0–{n_seeds - 1})",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "part_a_convergence.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "part_a_convergence.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved raw CSV/JSON, tables, and plots under: {out_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part A experiments.")
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--include-optional", action="store_true", help="Include Rosenbrock/Ackley n=30.")
    parser.add_argument("--include-bonus", action="store_true", help="Include Griewank n=10, 30.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    configs = list(MANDATORY_CONFIGS)
    if args.include_optional:
        configs.extend(OPTIONAL_CONFIGS)
    if args.include_bonus:
        configs.extend(BONUS_CONFIGS)

    seeds = list(range(args.n_seeds))
    t0 = time.perf_counter()
    records = run_experiments(configs, seeds)
    elapsed = time.perf_counter() - t0
    print(f"Completed {len(records)} runs in {elapsed:.2f}s.")
    save_outputs(records, configs, args.out_dir, args.n_seeds)


if __name__ == "__main__":
    main()