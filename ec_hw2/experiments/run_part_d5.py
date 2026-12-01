from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.run_part_d import (
    ALL_PROBLEMS,
    ALL_SELECTORS,
    RunTask,
    _execute_task,
    _is_valid_checkpoint,
    _load_default_nq_crossover,
    beta_to_ctrl_name,
    checkpoint_file,
)
from src.controllers import COMPUTATION_LEVELS, ComputationLevel
from src.metrics import summarize_errors, wilcoxon_holm

PROB_TITLES = {
    "rastrigin": "Rastrigin (n=10)",
    "ackley": "Ackley (n=10)",
    "rosenbrock": "Rosenbrock (n=10)",
    "nqueens_32": "N-Queens (N=32)",
}


@dataclass(frozen=True)
class SelectedConfig:
    problem: str
    role: str         # "best_H" | "best_G"
    ctrl_label: str   # "H1" | "H2" | "G"
    ckpt_ctrl: str    # "fixed_X" | "H2" | "G"
    selector: str     # "RWS" | "SUS"


def d5_restart_checkpoint(
    out_dir: Path,
    problem: str,
    selector: str,
    ckpt_ctrl: str,
    outer_seed: int,
    restart_idx: int,
) -> Path:
    """For r=0, reuse S2 checkpoint if it already exists; otherwise store under part_d5."""
    if restart_idx == 0:
        s2_ckpt = checkpoint_file(out_dir, problem, "S2", selector, ckpt_ctrl, outer_seed)
        if _is_valid_checkpoint(s2_ckpt):
            return s2_ckpt
    return (
        out_dir
        / "part_d5"
        / "checkpoints"
        / problem
        / selector
        / ckpt_ctrl
        / f"outer_{outer_seed:02d}_r{restart_idx}.json"
    )


def _ctrl_to_ckpt_name(
    ctrl_label: str,
    problem: str,
    selector: str,
    beta_star_s1: dict[str, dict[str, float]],
) -> str:
    if ctrl_label == "H1":
        return beta_to_ctrl_name(float(beta_star_s1[problem][selector]))
    return ctrl_label


def select_best_s3_configs(
    out_dir: Path,
    problems: list[str],
    mode: str = "best_config",
    selectors: list[str] | None = None,
) -> list[SelectedConfig]:
    """Read D4 S3 summary to identify best hand-designed (H1/H2) and general (G) configs."""
    d4_csv = out_dir / "tables" / "part_d_d4_controllers_summary.csv"
    h1_json = out_dir / "tables" / "part_d_h1_best_betas.json"
    if not d4_csv.exists():
        raise FileNotFoundError(f"Missing D4 summary table: {d4_csv}. Run analyze_part_d first.")
    if not h1_json.exists():
        raise FileNotFoundError(f"Missing H1 betas file: {h1_json}.")

    with h1_json.open("r", encoding="utf-8") as f:
        beta_star_s1 = json.load(f)["beta_star_S1"]

    s3_rows: list[dict[str, Any]] = []
    with d4_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["level"] == "S3":
                s3_rows.append(
                    {
                        "problem": row["problem"],
                        "selector": row["selector"],
                        "controller": row["controller"],
                        "median": float(row["median"]),
                        "success_rate": float(row["success_rate"]),
                        "mean": float(row["mean"]),
                        "iqr": float(row["iqr"]),
                    }
                )

    def rank_key(r: dict[str, Any]) -> tuple[float, float, float, float]:
        return (r["median"], -r["success_rate"], r["mean"], r["iqr"])

    chosen: list[SelectedConfig] = []
    allowed_sels = set(selectors or ALL_SELECTORS)

    for prob in problems:
        prob_rows = [r for r in s3_rows if r["problem"] == prob and r["selector"] in allowed_sels]
        if mode == "best_config":
            h_rows = sorted([r for r in prob_rows if r["controller"] in ("H1", "H2")], key=rank_key)
            g_rows = sorted([r for r in prob_rows if r["controller"] == "G"], key=rank_key)
            if not h_rows or not g_rows:
                raise ValueError(f"Incomplete S3 summary rows for problem '{prob}'.")
            bh, bg = h_rows[0], g_rows[0]
            chosen.append(
                SelectedConfig(
                    problem=prob,
                    role="best_H",
                    ctrl_label=bh["controller"],
                    ckpt_ctrl=_ctrl_to_ckpt_name(bh["controller"], prob, bh["selector"], beta_star_s1),
                    selector=bh["selector"],
                )
            )
            chosen.append(
                SelectedConfig(
                    problem=prob,
                    role="best_G",
                    ctrl_label="G",
                    ckpt_ctrl="G",
                    selector=bg["selector"],
                )
            )
        elif mode == "per_selector":
            for sel in sorted(allowed_sels):
                h_rows = sorted(
                    [r for r in prob_rows if r["selector"] == sel and r["controller"] in ("H1", "H2")],
                    key=rank_key,
                )
                g_rows = [r for r in prob_rows if r["selector"] == sel and r["controller"] == "G"]
                if not h_rows or not g_rows:
                    raise ValueError(f"Incomplete S3 summary rows for ({prob}, {sel}).")
                bh = h_rows[0]
                chosen.append(
                    SelectedConfig(
                        problem=prob,
                        role="best_H",
                        ctrl_label=bh["controller"],
                        ckpt_ctrl=_ctrl_to_ckpt_name(bh["controller"], prob, sel, beta_star_s1),
                        selector=sel,
                    )
                )
                chosen.append(
                    SelectedConfig(
                        problem=prob,
                        role="best_G",
                        ctrl_label="G",
                        ckpt_ctrl="G",
                        selector=sel,
                    )
                )
        else:
            raise ValueError(f"Unknown mode '{mode}'; use 'best_config' or 'per_selector'.")

    return chosen


def run_d5(
    *,
    problems: list[str],
    seeds: list[int],
    n_restarts: int,
    mode: str,
    selectors: list[str] | None,
    workers: int,
    out_dir: Path,
    nq_crossover: str,
    level_overrides: dict[str, ComputationLevel] | None = None,
    quiet: bool = False,
) -> dict[str, int]:
    lvl_map = level_overrides or COMPUTATION_LEVELS
    lvl_s2 = lvl_map["S2"]
    lvl_s3 = lvl_map["S3"]

    configs = select_best_s3_configs(out_dir, problems, mode=mode, selectors=selectors)
    if not quiet:
        print("=== Part D5 Selected S3 Configurations ===")
        for cfg in configs:
            print(f"  {cfg.problem:<11} | {cfg.role:<6} -> {cfg.ctrl_label} ({cfg.ckpt_ctrl}) with {cfg.selector}")

    # Collect pending tasks (both missing S3 single runs and missing 5x500 restarts)
    pending: dict[str, RunTask] = {}
    total_slots = 0

    for cfg in configs:
        for s in seeds:
            # 1x2500 single run (reuse existing S3 checkpoint)
            s3_ckpt = checkpoint_file(out_dir, cfg.problem, "S3", cfg.selector, cfg.ckpt_ctrl, s)
            total_slots += 1
            if not _is_valid_checkpoint(s3_ckpt):
                pending[str(s3_ckpt)] = RunTask(
                    problem=cfg.problem,
                    level="S3",
                    selector=cfg.selector,
                    controller=cfg.ckpt_ctrl,
                    seed=s,
                    mu=lvl_s3.mu,
                    g_max=lvl_s3.g_max,
                    max_evals=lvl_s3.max_evals,
                    nq_crossover=nq_crossover,
                    checkpoint_path=str(s3_ckpt),
                )

            # 5 independent restarts x (mu=500)
            for r in range(n_restarts):
                r_ckpt = d5_restart_checkpoint(out_dir, cfg.problem, cfg.selector, cfg.ckpt_ctrl, s, r)
                total_slots += 1
                if not _is_valid_checkpoint(r_ckpt):
                    restart_seed = s + 1000 * r  # disjoint across outer seeds, restarts, and evo RNG (+100_000)
                    pending[str(r_ckpt)] = RunTask(
                        problem=cfg.problem,
                        level="S2_restart",
                        selector=cfg.selector,
                        controller=cfg.ckpt_ctrl,
                        seed=restart_seed,
                        mu=lvl_s2.mu,
                        g_max=lvl_s2.g_max,
                        max_evals=lvl_s2.max_evals,
                        nq_crossover=nq_crossover,
                        checkpoint_path=str(r_ckpt),
                    )

    pending_list = list(pending.values())
    n_skipped = total_slots - len(pending_list)
    if not quiet:
        print(
            f"\nPart D5 Runner | total_slots={total_slots} | reused(ckpt)={n_skipped} | "
            f"pending={len(pending_list)} | workers={workers}"
        )

    if pending_list:
        for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[env_var] = "1"

        t0 = time.perf_counter()
        last_log = t0
        done = 0
        if workers <= 1:
            for task in pending_list:
                label, err, _ = _execute_task(task)
                done += 1
                now = time.perf_counter()
                if not quiet and (done == len(pending_list) or now - last_log >= 5.0):
                    dt = now - t0
                    eta = (dt / done) * (len(pending_list) - done)
                    print(f"  [{done:>4d}/{len(pending_list)}] elapsed={dt:6.1f}s | ETA={eta:6.1f}s | {label} (err={err:.3e})", flush=True)
                    last_log = now
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_execute_task, t) for t in pending_list]
                for fut in as_completed(futs):
                    label, err, _ = fut.result()
                    done += 1
                    now = time.perf_counter()
                    if not quiet and (done == len(pending_list) or now - last_log >= 5.0):
                        dt = now - t0
                        eta = (dt / done) * (len(pending_list) - done)
                        print(f"  [{done:>4d}/{len(pending_list)}] elapsed={dt:6.1f}s | ETA={eta:6.1f}s | {label} (err={err:.3e})", flush=True)
                        last_log = now

        if not quiet:
            print(f"Finished {done} pending D5 runs in {time.perf_counter() - t0:.1f}s.")

    # Aggregate results and write tables + plot
    _summarize_d5(out_dir, configs, seeds, n_restarts, quiet=quiet)
    return {"total": total_slots, "skipped": n_skipped, "executed": len(pending_list)}


def _summarize_d5(
    out_dir: Path,
    configs: list[SelectedConfig],
    seeds: list[int],
    n_restarts: int,
    quiet: bool = False,
) -> None:
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    raw_dir = out_dir / "raw"
    for d in (tbl_dir, fig_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    err_store: dict[tuple[str, str, str, str], np.ndarray] = {}  # (prob, group_key, role, scheme)

    # Group configs by problem (and selector if per_selector)
    grouped_cfgs: dict[tuple[str, str], dict[str, SelectedConfig]] = {}
    for cfg in configs:
        # In best_config mode there is 1 pair per problem; in per_selector, 1 pair per (problem, selector)
        g_key = cfg.problem if sum(1 for c in configs if c.problem == cfg.problem) == 2 else f"{cfg.problem}|{cfg.selector}"
        grouped_cfgs.setdefault(g_key, {})[cfg.role] = cfg

    for g_key, pair in grouped_cfgs.items():
        for role in ("best_H", "best_G"):
            cfg = pair[role]
            succ_tol = 0.5 if cfg.problem == "nqueens_32" else 1e-4

            # Scheme 1: 1 x 2500
            errs_1x = np.empty(len(seeds), dtype=np.float64)
            evals_1x = np.empty(len(seeds), dtype=np.float64)
            for idx, s in enumerate(seeds):
                p = checkpoint_file(out_dir, cfg.problem, "S3", cfg.selector, cfg.ckpt_ctrl, s)
                with p.open("r", encoding="utf-8") as f:
                    rec = json.load(f)
                errs_1x[idx] = float(rec["best_error"])
                evals_1x[idx] = float(rec["n_evals"])
                raw_rows.append(
                    {
                        "group": g_key, "problem": cfg.problem, "role": role,
                        "controller": cfg.ctrl_label, "ckpt_ctrl": cfg.ckpt_ctrl,
                        "selector": cfg.selector, "scheme": "1x2500", "seed": s,
                        "best_error": errs_1x[idx], "total_evals": evals_1x[idx],
                    }
                )

            # Scheme 2: 5 x 500 restarts (take best error across restarts)
            errs_5x = np.empty(len(seeds), dtype=np.float64)
            evals_5x = np.empty(len(seeds), dtype=np.float64)
            for idx, s in enumerate(seeds):
                r_errs = []
                used_evals = 0.0
                solved = False
                for r in range(n_restarts):
                    p = d5_restart_checkpoint(out_dir, cfg.problem, cfg.selector, cfg.ckpt_ctrl, s, r)
                    with p.open("r", encoding="utf-8") as f:
                        rec = json.load(f)
                    e_val = float(rec["best_error"])
                    r_errs.append(e_val)
                    if not solved:
                        used_evals += float(rec["n_evals"])
                        if cfg.problem == "nqueens_32" and e_val == 0.0:
                            solved = True
                errs_5x[idx] = float(np.min(r_errs))
                evals_5x[idx] = used_evals
                raw_rows.append(
                    {
                        "group": g_key, "problem": cfg.problem, "role": role,
                        "controller": cfg.ctrl_label, "ckpt_ctrl": cfg.ckpt_ctrl,
                        "selector": cfg.selector, "scheme": f"{n_restarts}x500", "seed": s,
                        "best_error": errs_5x[idx], "total_evals": evals_5x[idx],
                    }
                )

            for scheme, errs, evs in (("1x2500", errs_1x, evals_1x), (f"{n_restarts}x500", errs_5x, evals_5x)):
                stats = summarize_errors(errs, success_tol=succ_tol)
                err_store[(cfg.problem, g_key, role, scheme)] = errs
                summary_rows.append(
                    {
                        "group": g_key,
                        "problem": cfg.problem,
                        "role": role,
                        "controller": cfg.ctrl_label,
                        "ckpt_ctrl": cfg.ckpt_ctrl,
                        "selector": cfg.selector,
                        "scheme": scheme,
                        "mean_evals": float(np.mean(evs)),
                        **stats,
                    }
                )

    with (raw_dir / "part_d_d5_runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    with (tbl_dir / "part_d_d5_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Wilcoxon-Holm comparisons
    r_tag = f"{n_restarts}x500"
    comps = []
    for g_key, pair in grouped_cfgs.items():
        prob = pair["best_H"].problem
        h_1 = err_store[(prob, g_key, "best_H", "1x2500")]
        g_1 = err_store[(prob, g_key, "best_G", "1x2500")]
        h_5 = err_store[(prob, g_key, "best_H", r_tag)]
        g_5 = err_store[(prob, g_key, "best_G", r_tag)]
        comps.append((f"{g_key}|1x2500|H_vs_G", h_1, g_1))
        comps.append((f"{g_key}|{r_tag}|H_vs_G", h_5, g_5))
        comps.append((f"{g_key}|best_H|1x2500_vs_{r_tag}", h_1, h_5))
        comps.append((f"{g_key}|best_G|1x2500_vs_{r_tag}", g_1, g_5))

    w_rows = wilcoxon_holm(comps, alpha=0.05)
    with (tbl_dir / "part_d_d5_wilcoxon.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(w_rows[0].keys()))
        writer.writeheader()
        writer.writerows(w_rows)

    if not quiet:
        print(f"\n=== Part D5 Comparison Table (1x2500 vs {r_tag}, {len(seeds)} seeds) ===")
        hdr = (
            f"{'Group':<16} | {'Role':<6} | {'Cfg':<12} | {'Scheme':<6} | "
            f"{'Median':>9} | {'IQR':>9} | {'Mean +/- Std':>19} | {'Succ%':>6} | {'MeanEvals':>9}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in summary_rows:
            cfg_txt = f"{r['controller']}({r['selector']})"
            print(
                f"{r['group']:<16} | {r['role']:<6} | {cfg_txt:<12} | {r['scheme']:<6} | "
                f"{r['median']:>9.2e} | {r['iqr']:>9.2e} | "
                f"{r['mean']:>8.2e} +/- {r['std']:>8.1e} | {100.0 * r['success_rate']:>5.1f}% | {r['mean_evals']:>9.0f}"
            )

        print("\n=== Part D5 Wilcoxon Rank-Sum (Holm-corrected, alpha=0.05) ===")
        for w in w_rows:
            print(
                f"  {w['label']:<36} | medA={w['median_a']:.2e} | medB={w['median_b']:.2e} | "
                f"p_raw={w['p_raw']:.2e} | p_holm={w['p_holm']:.2e} | Sig={w['significant']}"
            )

    # Bar/errorbar comparison plot (median + IQR)
    g_keys = list(grouped_cfgs.keys())
    ncols = min(len(g_keys), 2)
    nrows = (len(g_keys) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 3.6 * nrows), squeeze=False)
    lookup = {(r["group"], r["role"], r["scheme"]): r for r in summary_rows}

    for idx, g_key in enumerate(g_keys):
        ax = axes[idx // ncols][idx % ncols]
        prob = grouped_cfgs[g_key]["best_H"].problem
        is_nq = prob == "nqueens_32"
        floor_v = 0.1 if is_nq else 1e-12

        x = np.arange(2)  # 0: best_H, 1: best_G
        width = 0.34
        for offset, scheme, col in ((-width / 2, "1x2500", "#1b9e77"), (width / 2, r_tag, "#d95f02")):
            meds, low_e, high_e = [], [], []
            for role in ("best_H", "best_G"):
                r = lookup[(g_key, role, scheme)]
                m = max(r["median"], floor_v)
                q25 = max(r["q25"], floor_v)
                q75 = max(r["q75"], floor_v)
                meds.append(m)
                low_e.append(max(0.0, m - q25))
                high_e.append(max(0.0, q75 - m))
            ax.bar(x + offset, meds, width, yerr=[low_e, high_e], capsize=4, label=scheme, color=col, alpha=0.85)

        h_cfg = grouped_cfgs[g_key]["best_H"]
        g_cfg = grouped_cfgs[g_key]["best_G"]
        ax.set_xticks(x)
        ax.set_xticklabels([f"Best H: {h_cfg.ctrl_label}\n({h_cfg.selector})", f"G\n({g_cfg.selector})"])
        ax.set_yscale("log")
        ax.set_ylabel("Median Final Error" + (" (floor 0.1=0)" if is_nq else " (log)"))
        ax.set_title(PROB_TITLES.get(prob, g_key))
        ax.grid(True, axis="y", which="both", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)

    for idx in range(len(g_keys), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(f"Part D5: Single Large Pop (1x2500) vs Restarts ({r_tag}) — Median & IQR ({len(seeds)} runs)", fontsize=11.5, y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "part_d_d5_restarts.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / "part_d_d5_restarts.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Run Part D5 (1x2500 vs 5x500 restarts).")
    parser.add_argument("--problems", nargs="+", default=list(ALL_PROBLEMS), choices=ALL_PROBLEMS)
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--n-restarts", type=int, default=5)
    parser.add_argument("--mode", type=str, default="best_config", choices=("best_config", "per_selector"))
    parser.add_argument("--selectors", nargs="+", default=None, choices=ALL_SELECTORS)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--nq-crossover", type=str, default=None, choices=("one_point", "uniform"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    nq_xo = args.nq_crossover or _load_default_nq_crossover(args.out_dir)
    run_d5(
        problems=args.problems,
        seeds=list(range(args.n_seeds)),
        n_restarts=args.n_restarts,
        mode=args.mode,
        selectors=args.selectors,
        workers=args.workers,
        out_dir=args.out_dir,
        nq_crossover=nq_xo,
    )


if __name__ == "__main__":
    main()