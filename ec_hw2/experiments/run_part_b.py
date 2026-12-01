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

from src.ga_binary import format_board_ascii, ga_binary, nqueens_conflicts
from src.ga_real import RunRecord
from src.metrics import wilcoxon_holm
from src.selection import select_rws, select_sus

MANDATORY_NS = [8, 12, 16, 32]
CROSSOVERS = ["one_point", "uniform"]
SELECTORS = [("RWS", select_rws), ("SUS", select_sus)]


def _med_iqr(values: list[float] | np.ndarray) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    q25, med, q75 = np.percentile(values, [25.0, 50.0, 75.0])
    return float(med), float(q75 - q25)


def plot_board(cols: np.ndarray, save_path: Path, title: str) -> None:
    """Save a crisp chessboard visualisation of an N-Queens solution."""
    N = len(cols)
    board = (np.indices((N, N)).sum(axis=0)) % 2
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    ax.imshow(board, cmap="Pastel1", interpolation="nearest")
    for r, c in enumerate(cols):
        ax.text(c, r, "Q", ha="center", va="center", fontsize=11, fontweight="bold", color="#1a1a1a")
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title(title)
    ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color="#444444", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def run_part_b(ns: list[int], seeds: list[int], out_dir: Path) -> None:
    raw_dir = out_dir / "raw"
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    for d in (raw_dir, tbl_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    records: list[RunRecord] = []
    grouped: dict[tuple[int, str, str], list[RunRecord]] = {}

    t0 = time.perf_counter()
    for N in ns:
        for xo in CROSSOVERS:
            for sel_name, sel_fn in SELECTORS:
                recs = []
                for seed in seeds:
                    rec = ga_binary(
                        N=N,
                        selection_fn=sel_fn,
                        crossover_type=xo,
                        encoding="binary",
                        mu=100,
                        g_max=200,
                        max_evals=200_000,
                        seed=seed,
                        track_metrics=True,
                        selector_name=sel_name,
                    )
                    recs.append(rec)
                    records.append(rec)
                grouped[(N, xo, sel_name)] = recs
    elapsed = time.perf_counter() - t0
    print(f"Completed {len(records)} Part B runs in {elapsed:.2f}s.")

    # Save raw CSV and JSON
    csv_path = raw_dir / "part_b_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "N", "crossover", "selector", "seed", "best_attacks",
            "solved", "stop_reason", "n_gens", "n_evals", "mean_hamming_div",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (N, xo, sel_name), recs in grouped.items():
            for r in recs:
                writer.writerow(
                    {
                        "N": N,
                        "crossover": xo,
                        "selector": sel_name,
                        "seed": r.seed,
                        "best_attacks": int(r.best_error),
                        "solved": int(r.stop_reason == "solution_found"),
                        "stop_reason": r.stop_reason,
                        "n_gens": r.n_gens,
                        "n_evals": r.n_evals,
                        "mean_hamming_div": float(np.mean(r.history_diversity)),
                    }
                )

    with (raw_dir / "part_b_raw.json").open("w", encoding="utf-8") as f:
        json.dump([r.to_json_dict() for r in records], f)

    # Summary table
    summary_rows = []
    print("\n=== Part B Summary Table (30 seeds, mu=100, G_max=200, modulo-N repair) ===")
    header = (
        f"{'N':>2} | {'Crossover':<9} | {'Sel':<3} | {'Succ':>7} | "
        f"{'Gens Med (IQR)':>15} | {'Evals Med (IQR)':>18} | "
        f"{'Atk Med (IQR)':>13} | {'Atk Mean+/-Std':>14} | {'Mean HamDiv':>11}"
    )
    print(header)
    print("-" * len(header))

    for N in ns:
        for xo in CROSSOVERS:
            for sel_name, _ in SELECTORS:
                recs = grouped[(N, xo, sel_name)]
                solved = [r for r in recs if r.stop_reason == "solution_found"]
                succ_rate = len(solved) / len(recs)
                g_med, g_iqr = _med_iqr([r.n_gens for r in solved])
                e_med, e_iqr = _med_iqr([r.n_evals for r in solved])
                atks = np.array([r.best_error for r in recs], dtype=np.float64)
                a_med, a_iqr = _med_iqr(atks)
                a_mean = float(np.mean(atks))
                a_std = float(np.std(atks, ddof=1)) if atks.size > 1 else 0.0
                mean_divs = [float(np.mean(r.history_diversity)) for r in recs]
                h_mean = float(np.mean(mean_divs))
                h_std = float(np.std(mean_divs, ddof=1)) if len(mean_divs) > 1 else 0.0

                row = {
                    "N": N,
                    "crossover": xo,
                    "selector": sel_name,
                    "n_solved": len(solved),
                    "n_runs": len(recs),
                    "success_rate": succ_rate,
                    "gens_median_solved": g_med,
                    "gens_iqr_solved": g_iqr,
                    "evals_median_solved": e_med,
                    "evals_iqr_solved": e_iqr,
                    "attacks_median": a_med,
                    "attacks_iqr": a_iqr,
                    "attacks_mean": a_mean,
                    "attacks_std": a_std,
                    "hamming_div_mean": h_mean,
                    "hamming_div_std": h_std,
                }
                summary_rows.append(row)

                g_str = f"{g_med:5.1f} ({g_iqr:5.1f})" if solved else "    N/A        "
                e_str = f"{e_med:7.0f} ({e_iqr:6.0f})" if solved else "        N/A       "
                print(
                    f"{N:>2} | {xo:<9} | {sel_name:<3} | {len(solved):>2}/{len(recs):<2} "
                    f"({100*succ_rate:3.0f}%)"[:-1] + "% | "
                    f"{g_str:>15} | {e_str:>18} | "
                    f"{a_med:5.1f} ({a_iqr:5.1f}) | {a_mean:5.2f} +/- {a_std:4.2f} | "
                    f"{h_mean:.4f}+/-{h_std:.3f}"
                )

    with (tbl_dir / "part_b_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Wilcoxon-Holm test on final attacking pairs (RWS vs SUS)
    comps = []
    for N in ns:
        for xo in CROSSOVERS:
            a = np.array([r.best_error for r in grouped[(N, xo, "RWS")]])
            b = np.array([r.best_error for r in grouped[(N, xo, "SUS")]])
            comps.append((f"N={N} ({xo})", a, b))
    w_rows = wilcoxon_holm(comps, alpha=0.05)
    print("\n=== Part B Wilcoxon Rank-Sum (Final Attacks: RWS vs SUS, Holm-corrected) ===")
    for w in w_rows:
        print(
            f"{w['label']:<18} | Med RWS={w['median_a']:4.1f} | Med SUS={w['median_b']:4.1f} | "
            f"p_raw={w['p_raw']:.3e} | p_holm={w['p_holm']:.3e} | Sig={w['significant']}"
        )
    with (tbl_dir / "part_b_wilcoxon.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(w_rows[0].keys()))
        writer.writeheader()
        writer.writerows(w_rows)

    # Extract and verify one N=16 solution board
    n16_sol: RunRecord | None = None
    for xo in CROSSOVERS:
        for sel_name, _ in SELECTORS:
            for r in grouped.get((16, xo, sel_name), []):
                if r.stop_reason == "solution_found":
                    n16_sol = r
                    break
            if n16_sol is not None:
                break
        if n16_sol is not None:
            break

    if n16_sol is not None:
        cols16 = n16_sol.best_solution.astype(np.int64)
        assert nqueens_conflicts(cols16, 16) == 0, "Verified N=16 solution has conflicts!"
        print(
            f"\n=== Verified N=16 Solution ({n16_sol.problem}, {n16_sol.selector}, "
            f"seed={n16_sol.seed}, gen={n16_sol.n_gens}, evals={n16_sol.n_evals}) ==="
        )
        print(f"Column vector (row 0..15): {cols16.tolist()}")
        print(format_board_ascii(cols16))
        plot_board(
            cols16,
            fig_dir / "part_b_n16_board.png",
            f"N=16 Solution ({n16_sol.selector}, seed={n16_sol.seed}, gen={n16_sol.n_gens})",
        )
    else:
        print("\n[NOTE] No N=16 zero-conflict solution was found in this run set.")

    # Plot Hamming diversity trajectories over generations (RWS vs SUS)
    plot_ns = [N for N in ns if N in (8, 16, 32)]
    fig, axes = plt.subplots(len(plot_ns), 2, figsize=(10.5, 3.3 * len(plot_ns)), squeeze=False)
    colors = {"RWS": "#d95f02", "SUS": "#1b9e77"}
    for r_i, N in enumerate(plot_ns):
        for c_i, xo in enumerate(CROSSOVERS):
            ax = axes[r_i][c_i]
            for sel_name, _ in SELECTORS:
                recs = grouped[(N, xo, sel_name)]
                max_len = max(r.history_diversity.size for r in recs)
                padded = np.full((len(recs), max_len), np.nan, dtype=np.float64)
                for k, r in enumerate(recs):
                    padded[k, : r.history_diversity.size] = r.history_diversity
                mean_curve = np.nanmean(padded, axis=0)
                q25 = np.nanpercentile(padded, 25.0, axis=0)
                q75 = np.nanpercentile(padded, 75.0, axis=0)
                gens = np.arange(max_len)
                ax.plot(gens, mean_curve, label=sel_name, color=colors[sel_name], linewidth=1.8)
                ax.fill_between(gens, q25, q75, color=colors[sel_name], alpha=0.18)
            ax.set_title(f"N={N} — {xo.replace('_', '-')} crossover")
            ax.set_xlabel("Generation")
            ax.set_ylabel("Mean Hamming Diversity")
            ax.set_ylim(0.0, 0.55)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(frameon=False)

    fig.suptitle(f"Part B: Mean Hamming Diversity over Generations ({len(seeds)} runs)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "part_b_diversity.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "part_b_diversity.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Part B raw data, tables, board, and diversity plots under: {out_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part B N-Queens experiments.")
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_part_b(MANDATORY_NS, list(range(args.n_seeds)), args.out_dir)


if __name__ == "__main__":
    main()