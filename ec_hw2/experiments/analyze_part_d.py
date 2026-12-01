from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

from experiments.run_part_d import (
    ALL_LEVELS,
    ALL_PROBLEMS,
    ALL_SELECTORS,
    beta_to_ctrl_name,
    checkpoint_file,
)
from src.controllers import BETA_GRID, COMPUTATION_LEVELS
from src.metrics import summarize_errors, wilcoxon_holm

PROB_TITLES = {
    "rastrigin": "Rastrigin (n=10)",
    "ackley": "Ackley (n=10)",
    "rosenbrock": "Rosenbrock (n=10)",
    "nqueens_32": "N-Queens (N=32)",
}


def load_runs(
    out_dir: Path,
    problem: str,
    level: str,
    selector: str,
    controller: str,
    seeds: list[int],
) -> list[dict[str, Any]]:
    runs = []
    for s in seeds:
        p = checkpoint_file(out_dir, problem, level, selector, controller, s)
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        with p.open("r", encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def _pad_histories(runs: list[dict[str, Any]], key: str) -> np.ndarray:
    max_len = max(len(r[key]) for r in runs)
    mat = np.full((len(runs), max_len), np.nan, dtype=np.float64)
    for i, r in enumerate(runs):
        vals = r[key]
        mat[i, : len(vals)] = vals
    return mat


def generate_d2(
    out_dir: Path,
    problems: list[str],
    seeds: list[int],
    level: str = "S1",
) -> None:
    """D2: I(t) and diversity over generations at beta in {1, 4} for RWS vs SUS."""
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    betas_d2 = (1.0, 4.0)
    rows: list[dict[str, Any]] = []
    div_comps: list[tuple[str, np.ndarray, np.ndarray]] = []
    var_comps: list[tuple[str, np.ndarray, np.ndarray]] = []

    fig_I, axes_I = plt.subplots(len(problems), 2, figsize=(11.0, 2.9 * len(problems)), squeeze=False)
    fig_D, axes_D = plt.subplots(len(problems), 2, figsize=(11.0, 2.9 * len(problems)), squeeze=False)
    colors = {"RWS": "#d95f02", "SUS": "#1b9e77"}

    for r_i, prob in enumerate(problems):
        for c_i, beta in enumerate(betas_d2):
            ctrl = beta_to_ctrl_name(beta)
            ax_i = axes_I[r_i][c_i]
            ax_d = axes_D[r_i][c_i]

            by_sel: dict[str, dict[str, np.ndarray]] = {}
            for sel in ALL_SELECTORS:
                runs = load_runs(out_dir, prob, level, sel, ctrl, seeds)
                mat_I = _pad_histories(runs, "history_selection_intensity")
                mat_D = _pad_histories(runs, "history_diversity")

                mean_I = np.nanmean(mat_I, axis=0)
                std_I = np.nanstd(mat_I, axis=0, ddof=1)
                gens_I = np.arange(mat_I.shape[1])

                mean_D = np.nanmean(mat_D, axis=0)
                std_D = np.nanstd(mat_D, axis=0, ddof=1)
                gens_D = np.arange(mat_D.shape[1])

                ax_i.plot(gens_I, mean_I, label=sel, color=colors[sel], linewidth=1.6)
                ax_i.fill_between(gens_I, mean_I - std_I, mean_I + std_I, color=colors[sel], alpha=0.22)

                ax_d.plot(gens_D, mean_D, label=sel, color=colors[sel], linewidth=1.6)
                ax_d.fill_between(gens_D, np.maximum(0.0, mean_D - std_D), mean_D + std_D, color=colors[sel], alpha=0.22)

                # Per-run summaries
                run_mean_I = np.array([float(np.mean(r["history_selection_intensity"])) for r in runs])
                run_var_I = np.array([float(np.var(r["history_selection_intensity"], ddof=1)) for r in runs])
                run_mean_D = np.array([float(np.mean(r["history_diversity"])) for r in runs])
                run_final_D = np.array([float(r["history_diversity"][-1]) for r in runs])
                by_sel[sel] = {"var_I": run_var_I, "final_D": run_final_D}

                rows.append(
                    {
                        "problem": prob,
                        "level": level,
                        "beta": beta,
                        "selector": sel,
                        "mean_I_med": float(np.median(run_mean_I)),
                        "mean_I_iqr": float(np.percentile(run_mean_I, 75) - np.percentile(run_mean_I, 25)),
                        "mean_I_mean": float(np.mean(run_mean_I)),
                        "mean_I_std": float(np.std(run_mean_I, ddof=1)),
                        "across_gen_var_I_med": float(np.median(run_var_I)),
                        "across_gen_var_I_mean": float(np.mean(run_var_I)),
                        "across_gen_var_I_std": float(np.std(run_var_I, ddof=1)),
                        "mean_div_mean": float(np.mean(run_mean_D)),
                        "mean_div_std": float(np.std(run_mean_D, ddof=1)),
                        "final_div_med": float(np.median(run_final_D)),
                        "final_div_iqr": float(np.percentile(run_final_D, 75) - np.percentile(run_final_D, 25)),
                        "final_div_mean": float(np.mean(run_final_D)),
                        "final_div_std": float(np.std(run_final_D, ddof=1)),
                    }
                )

            div_comps.append((f"{prob} b={beta:g} final_div", by_sel["RWS"]["final_D"], by_sel["SUS"]["final_D"]))
            var_comps.append((f"{prob} b={beta:g} var_I", by_sel["RWS"]["var_I"], by_sel["SUS"]["var_I"]))

            ax_i.set_title(f"{PROB_TITLES[prob]} — $\\beta={beta:g}$")
            ax_i.set_xlabel("Generation")
            ax_i.set_ylabel("Selection Intensity $I(t)$")
            ax_i.grid(True, linestyle="--", alpha=0.35)
            ax_i.legend(frameon=False)

            ax_d.set_title(f"{PROB_TITLES[prob]} — $\\beta={beta:g}$")
            ax_d.set_xlabel("Generation")
            ax_d.set_ylabel("Normalised Diversity")
            ax_d.grid(True, linestyle="--", alpha=0.35)
            ax_d.legend(frameon=False)

    fig_I.suptitle(f"Part D2: Realised Selection Intensity $I(t)$ (mean $\\pm$ std, {len(seeds)} runs, {level})", fontsize=12, y=1.01)
    fig_I.tight_layout()
    fig_I.savefig(fig_dir / "part_d_d2_intensity.png", dpi=200, bbox_inches="tight")
    fig_I.savefig(fig_dir / "part_d_d2_intensity.pdf", bbox_inches="tight")
    plt.close(fig_I)

    fig_D.suptitle(f"Part D2: Population Diversity (mean $\\pm$ std, {len(seeds)} runs, {level})", fontsize=12, y=1.01)
    fig_D.tight_layout()
    fig_D.savefig(fig_dir / "part_d_d2_diversity.png", dpi=200, bbox_inches="tight")
    fig_D.savefig(fig_dir / "part_d_d2_diversity.pdf", bbox_inches="tight")
    plt.close(fig_D)

    with (tbl_dir / "part_d_d2_decomposition.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    w_d2 = wilcoxon_holm(var_comps + div_comps, alpha=0.05)
    with (tbl_dir / "part_d_d2_wilcoxon.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(w_d2[0].keys()))
        writer.writeheader()
        writer.writerows(w_d2)

    print(f"\n=== D2 Decomposition Summary ({level}, {len(seeds)} runs) ===")
    print(f"{'Problem':<11} | {'beta':>4} | {'Sel':<3} | {'Mean I(t) +/- std':>18} | {'Var_gen(I) mean':>15} | {'Final Div +/- std':>18}")
    print("-" * 82)
    for r in rows:
        print(
            f"{r['problem']:<11} | {r['beta']:>4g} | {r['selector']:<3} | "
            f"{r['mean_I_mean']:>7.4f} +/- {r['mean_I_std']:<6.4f} | "
            f"{r['across_gen_var_I_mean']:>15.5f} | "
            f"{r['final_div_mean']:>7.4f} +/- {r['final_div_std']:<6.4f}"
        )


def generate_d3(
    out_dir: Path,
    problems: list[str],
    levels: list[str],
    seeds: list[int],
) -> None:
    """D3: Heatmap of median final error over (beta, level) per problem and selector."""
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    opt_rows: list[dict[str, Any]] = []

    fig, axes = plt.subplots(len(problems), 2, figsize=(11.5, 3.1 * len(problems)), squeeze=False)

    for r_i, prob in enumerate(problems):
        succ_tol = 0.5 if prob == "nqueens_32" else 1e-4
        # Collect matrices for both selectors so colourbar scale is shared per problem
        mats: dict[str, np.ndarray] = {}
        best_idx_map: dict[str, list[int]] = {}

        for sel in ALL_SELECTORS:
            mat = np.zeros((len(levels), len(BETA_GRID)), dtype=np.float64)
            best_cols: list[int] = []
            for li, lvl in enumerate(levels):
                candidates = []
                for bi, beta in enumerate(BETA_GRID):
                    runs = load_runs(out_dir, prob, lvl, sel, beta_to_ctrl_name(beta), seeds)
                    errs = np.array([r["best_error"] for r in runs], dtype=np.float64)
                    stats = summarize_errors(errs, success_tol=succ_tol)
                    mat[li, bi] = stats["median"]
                    summary_rows.append(
                        {"problem": prob, "selector": sel, "level": lvl, "beta": beta, **stats}
                    )
                    key = (stats["median"], -stats["success_rate"], stats["mean"], stats["iqr"])
                    candidates.append((key, bi, beta, stats["median"]))
                candidates.sort(key=lambda x: x[0])
                best_cols.append(candidates[0][1])
                opt_rows.append(
                    {
                        "problem": prob,
                        "selector": sel,
                        "level": lvl,
                        "beta_opt": candidates[0][2],
                        "median_error": candidates[0][3],
                    }
                )
            mats[sel] = mat
            best_idx_map[sel] = best_cols

        both = np.concatenate([mats["RWS"].ravel(), mats["SUS"].ravel()])
        is_nq = prob == "nqueens_32"
        if is_nq:
            vmin, vmax = float(np.min(both)), max(float(np.max(both)), 1.0)
            norm = None
        else:
            pos = np.maximum(both, 1e-12)
            vmin, vmax = float(np.min(pos)), float(np.max(pos))
            norm = LogNorm(vmin=vmin, vmax=max(vmax, vmin * 1.01))

        for c_i, sel in enumerate(ALL_SELECTORS):
            ax = axes[r_i][c_i]
            data = mats[sel] if is_nq else np.maximum(mats[sel], 1e-12)
            im = ax.imshow(
                data,
                cmap="viridis_r",
                aspect="auto",
                norm=norm,
                vmin=vmin if is_nq else None,
                vmax=vmax if is_nq else None,
            )
            ax.set_xticks(range(len(BETA_GRID)))
            ax.set_xticklabels([f"{b:g}" for b in BETA_GRID])
            ax.set_yticks(range(len(levels)))
            ax.set_yticklabels([f"{lv} ($\\mu$={COMPUTATION_LEVELS[lv].mu})" for lv in levels])
            ax.set_xlabel("Selection Pressure $\\beta$")
            ax.set_ylabel("Computation Level")
            ax.set_title(f"{PROB_TITLES[prob]} — {sel}")

            # Annotate cells and box the optimal beta per level
            for li in range(len(levels)):
                for bi in range(len(BETA_GRID)):
                    val = mats[sel][li, bi]
                    txt = f"{val:.1f}" if is_nq else f"{val:.1e}"
                    rgba = im.to_rgba(data[li, bi])
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    ax.text(
                        bi, li, txt, ha="center", va="center", fontsize=8,
                        color="black" if lum > 0.55 else "white",
                        fontweight="bold" if bi == best_idx_map[sel][li] else "normal",
                    )
                opt_b = best_idx_map[sel][li]
                ax.add_patch(
                    Rectangle((opt_b - 0.48, li - 0.48), 0.96, 0.96, fill=False, edgecolor="#ff3333", linewidth=2.0)
                )

            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Median Error" + ("" if is_nq else " (log)"))

    fig.suptitle(
        f"Part D3: Median Final Error over ($\\beta$, Level) — Red Box = Optimal $\\beta^*$ ({len(seeds)} runs)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "part_d_d3_heatmaps.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "part_d_d3_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)

    with (tbl_dir / "part_d_d3_grid_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with (tbl_dir / "part_d_d3_opt_beta.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(opt_rows[0].keys()))
        writer.writeheader()
        writer.writerows(opt_rows)

    print(f"\n=== D3 Optimal beta* Movement Across Levels ({len(seeds)} runs) ===")
    opt_lookup = {(r["problem"], r["selector"], r["level"]): r for r in opt_rows}
    print(f"{'Problem':<11} | {'Sel':<3} | " + " | ".join(f"{lv} beta* (med)" for lv in levels))
    print("-" * 70)
    for prob in problems:
        for sel in ALL_SELECTORS:
            parts = []
            for lv in levels:
                r = opt_lookup[(prob, sel, lv)]
                m_str = f"{r['median_error']:.1f}" if prob == "nqueens_32" else f"{r['median_error']:.2e}"
                parts.append(f"{r['beta_opt']:>4g} ({m_str:>8})")
            print(f"{prob:<11} | {sel:<3} | " + " | ".join(parts))


def generate_d4(
    out_dir: Path,
    problems: list[str],
    levels: list[str],
    seeds: list[int],
) -> None:
    """D4: Bitter Lesson log-log scaling plots (H1, H2, G) + Wilcoxon-Holm tables."""
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    h1_meta_path = tbl_dir / "part_d_h1_best_betas.json"
    if not h1_meta_path.exists():
        raise FileNotFoundError(f"Missing H1 tuned betas file: {h1_meta_path}")
    with h1_meta_path.open("r", encoding="utf-8") as f:
        beta_star_s1 = json.load(f)["beta_star_S1"]

    ctrl_labels = ("H1", "H2", "G")
    summary_rows: list[dict[str, Any]] = []
    ctrl_comps: list[tuple[str, np.ndarray, np.ndarray]] = []
    sel_comps: list[tuple[str, np.ndarray, np.ndarray]] = []

    fig, axes = plt.subplots(len(problems), 2, figsize=(11.5, 3.1 * len(problems)), squeeze=False)
    style = {
        "H1": ("#1b9e77", "o", "-"),
        "H2": ("#7570b3", "s", "--"),
        "G": ("#d95f02", "^", "-."),
    }

    for r_i, prob in enumerate(problems):
        is_nq = prob == "nqueens_32"
        succ_tol = 0.5 if is_nq else 1e-4

        err_cache: dict[tuple[str, str, str], np.ndarray] = {}

        for c_i, sel in enumerate(ALL_SELECTORS):
            ax = axes[r_i][c_i]
            h1_beta = float(beta_star_s1[prob][sel])
            ctrl_to_ckpt = {"H1": beta_to_ctrl_name(h1_beta), "H2": "H2", "G": "G"}

            for c_label in ctrl_labels:
                xs, meds, q25s, q75s = [], [], [], []
                for lvl in levels:
                    runs = load_runs(out_dir, prob, lvl, sel, ctrl_to_ckpt[c_label], seeds)
                    errs = np.array([r["best_error"] for r in runs], dtype=np.float64)
                    evals = np.array([r["n_evals"] for r in runs], dtype=np.float64)
                    err_cache[(lvl, sel, c_label)] = errs

                    stats = summarize_errors(errs, success_tol=succ_tol)
                    med_evals = float(np.median(evals))
                    summary_rows.append(
                        {
                            "problem": prob,
                            "selector": sel,
                            "level": lvl,
                            "mu": COMPUTATION_LEVELS[lvl].mu,
                            "controller": c_label,
                            "h1_beta": h1_beta if c_label == "H1" else float("nan"),
                            "median_evals": med_evals,
                            "mean_evals": float(np.mean(evals)),
                            **stats,
                        }
                    )
                    xs.append(med_evals)
                    meds.append(stats["median"])
                    q25s.append(stats["q25"])
                    q75s.append(stats["q75"])

                col, mk, ls = style[c_label]
                floor_val = 0.1 if is_nq else 1e-12
                y_med = np.maximum(np.asarray(meds), floor_val)
                y_low = np.maximum(np.asarray(q25s), floor_val)
                y_high = np.maximum(np.asarray(q75s), floor_val)
                yerr = np.vstack([np.maximum(0.0, y_med - y_low), np.maximum(0.0, y_high - y_med)])

                label_txt = f"H1 ($\\beta^*_{{S1}}={h1_beta:g}$)" if c_label == "H1" else c_label
                ax.errorbar(
                    xs, y_med, yerr=yerr, label=label_txt, color=col,
                    marker=mk, linestyle=ls, linewidth=1.8, markersize=6, capsize=3,
                )
                if is_nq:
                    for x_pt, raw_m in zip(xs, meds):
                        if raw_m == 0.0:
                            ax.annotate("0", (x_pt, floor_val), textcoords="offset points", xytext=(0, 6),
                                        ha="center", fontsize=8, color=col, fontweight="bold")

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{PROB_TITLES[prob]} — {sel}")
            ax.set_xlabel("Function Evaluations (log scale)")
            ax.set_ylabel("Median Final Error" + (" (floor 0.1=0)" if is_nq else " (log scale)"))
            ax.grid(True, which="both", linestyle="--", alpha=0.35)
            ax.legend(frameon=False, fontsize=8.5)

            # Pairwise controller comparisons (Wilcoxon) per (prob, level, sel)
            for lvl in levels:
                for a_lbl, b_lbl in (("H1", "G"), ("H2", "G"), ("H1", "H2")):
                    ctrl_comps.append(
                        (f"{prob}|{lvl}|{sel}|{a_lbl}_vs_{b_lbl}", err_cache[(lvl, sel, a_lbl)], err_cache[(lvl, sel, b_lbl)])
                    )

        # RWS vs SUS comparisons per (prob, level, controller)
        for lvl in levels:
            for c_label in ctrl_labels:
                sel_comps.append(
                    (f"{prob}|{lvl}|{c_label}|RWS_vs_SUS", err_cache[(lvl, "RWS", c_label)], err_cache[(lvl, "SUS", c_label)])
                )

    fig.suptitle(
        f"Part D4: Median Final Error vs Evaluations — H1, H2, G (IQR bars, {len(seeds)} runs)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "part_d_d4_bitter_lesson.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "part_d_d4_bitter_lesson.pdf", bbox_inches="tight")
    plt.close(fig)

    with (tbl_dir / "part_d_d4_controllers_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    w_ctrl = wilcoxon_holm(ctrl_comps, alpha=0.05)
    with (tbl_dir / "part_d_d4_wilcoxon_controllers.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(w_ctrl[0].keys()))
        writer.writeheader()
        writer.writerows(w_ctrl)

    w_sel = wilcoxon_holm(sel_comps, alpha=0.05)
    with (tbl_dir / "part_d_d4_wilcoxon_selectors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(w_sel[0].keys()))
        writer.writeheader()
        writer.writerows(w_sel)

    print(f"\n=== D4 Controllers Summary ({len(seeds)} runs) ===")
    print(f"{'Problem':<11} | {'Lvl':<2} | {'Sel':<3} | {'Ctrl':<3} | {'Median':>9} | {'IQR':>9} | {'Mean +/- Std':>19} | {'Succ%':>6}")
    print("-" * 82)
    for r in summary_rows:
        print(
            f"{r['problem']:<11} | {r['level']:<2} | {r['selector']:<3} | {r['controller']:<3} | "
            f"{r['median']:>9.2e} | {r['iqr']:>9.2e} | "
            f"{r['mean']:>8.2e} +/- {r['std']:>8.1e} | {100.0 * r['success_rate']:>5.1f}%"
        )

    print("\n=== D4 Wilcoxon-Holm: Controllers (significant pairs, alpha=0.05) ===")
    sig_ctrl = [w for w in w_ctrl if w["significant"]]
    print(f"Total comparisons: {len(w_ctrl)} | Significant after Holm: {len(sig_ctrl)}")
    for w in sig_ctrl:
        print(
            f"  {w['label']:<36} | medA={w['median_a']:.2e} | medB={w['median_b']:.2e} | "
            f"p_raw={w['p_raw']:.2e} | p_holm={w['p_holm']:.2e}"
        )

    print("\n=== D4 Wilcoxon-Holm: RWS vs SUS (significant pairs, alpha=0.05) ===")
    sig_sel = [w for w in w_sel if w["significant"]]
    print(f"Total comparisons: {len(w_sel)} | Significant after Holm: {len(sig_sel)}")
    for w in sig_sel:
        print(
            f"  {w['label']:<36} | medRWS={w['median_a']:.2e} | medSUS={w['median_b']:.2e} | "
            f"p_raw={w['p_raw']:.2e} | p_holm={w['p_holm']:.2e}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Part D (D2, D3, D4) tables and plots.")
    parser.add_argument("--problems", nargs="+", default=list(ALL_PROBLEMS), choices=ALL_PROBLEMS)
    parser.add_argument("--levels", nargs="+", default=list(ALL_LEVELS), choices=ALL_LEVELS)
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--d2-level", type=str, default="S1", choices=ALL_LEVELS)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    seeds = list(range(args.n_seeds))
    generate_d2(args.out_dir, args.problems, seeds, level=args.d2_level)
    generate_d3(args.out_dir, args.problems, args.levels, seeds)
    generate_d4(args.out_dir, args.problems, args.levels, seeds)
    print(f"\nAll D2/D3/D4 tables and figures saved under: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()