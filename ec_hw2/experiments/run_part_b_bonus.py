from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
import numpy as np

from src.ga_binary import ga_binary
from src.metrics import wilcoxon_holm
from src.selection import select_rws, select_sus


def main() -> None:
    parser = argparse.ArgumentParser(description="Part B Bonus: Gray coding & N=64.")
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--gray", action="store_true", help="Compare Binary vs Gray on N in {8, 16, 32}.")
    parser.add_argument("--n64", action="store_true", help="Run N=64 (binary, uniform/one_point, RWS/SUS).")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if not args.gray and not args.n64:
        args.gray = True
        args.n64 = True

    seeds = list(range(args.n_seeds))
    tbl_dir = args.out_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    if args.gray:
        print("\n=== Part B Bonus: Standard Binary vs Gray Coding (uniform crossover, SUS) ===")
        t0 = time.perf_counter()
        rows = []
        comps = []
        for N in (8, 16, 32):
            by_enc: dict[str, list] = {}
            for enc in ("binary", "gray"):
                recs = [
                    ga_binary(N=N, selection_fn=select_sus, crossover_type="uniform",
                              encoding=enc, seed=s, selector_name="SUS")
                    for s in seeds
                ]
                by_enc[enc] = recs
                solved = [r for r in recs if r.stop_reason == "solution_found"]
                atks = np.array([r.best_error for r in recs], dtype=np.float64)
                med_g = float(np.median([r.n_gens for r in solved])) if solved else float("nan")
                rows.append({
                    "N": N, "encoding": enc, "n_solved": len(solved),
                    "success_rate": len(solved) / len(recs),
                    "gens_median_solved": med_g,
                    "attacks_median": float(np.median(atks)),
                    "attacks_mean": float(np.mean(atks)),
                    "attacks_std": float(np.std(atks, ddof=1)),
                })
                print(
                    f"N={N:>2} | {enc:<6} | Succ={len(solved):>2}/{len(recs)} | "
                    f"MedGens={med_g:5.1f} | Atk Med={np.median(atks):4.1f} | "
                    f"Mean={np.mean(atks):4.2f}+/-{np.std(atks, ddof=1):4.2f}"
                )
            comps.append((
                f"N={N} bin vs gray",
                np.array([r.best_error for r in by_enc["binary"]]),
                np.array([r.best_error for r in by_enc["gray"]]),
            ))
        for w in wilcoxon_holm(comps):
            print(f"  Wilcoxon {w['label']}: p_raw={w['p_raw']:.3e}, p_holm={w['p_holm']:.3e}, sig={w['significant']}")
        with (tbl_dir / "part_b_bonus_gray.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Gray bonus finished in {time.perf_counter() - t0:.2f}s.")

    if args.n64:
        print("\n=== Part B Bonus: N=64 (30 seeds, mu=100, G_max=200) ===")
        t0 = time.perf_counter()
        rows = []
        for xo in ("one_point", "uniform"):
            for sel_name, sel_fn in (("RWS", select_rws), ("SUS", select_sus)):
                recs = [
                    ga_binary(N=64, selection_fn=sel_fn, crossover_type=xo,
                              encoding="binary", seed=s, selector_name=sel_name)
                    for s in seeds
                ]
                solved = [r for r in recs if r.stop_reason == "solution_found"]
                atks = np.array([r.best_error for r in recs], dtype=np.float64)
                divs = [float(np.mean(r.history_diversity)) for r in recs]
                q25, med, q75 = np.percentile(atks, [25.0, 50.0, 75.0])
                rows.append({
                    "N": 64, "crossover": xo, "selector": sel_name,
                    "n_solved": len(solved), "success_rate": len(solved) / len(recs),
                    "attacks_median": float(med), "attacks_iqr": float(q75 - q25),
                    "attacks_mean": float(np.mean(atks)), "attacks_std": float(np.std(atks, ddof=1)),
                    "hamming_div_mean": float(np.mean(divs)),
                })
                print(
                    f"N=64 | {xo:<9} | {sel_name:<3} | Succ={len(solved):>2}/{len(recs)} | "
                    f"Atk Med={med:5.1f} (IQR={q75-q25:4.1f}) | "
                    f"Mean={np.mean(atks):5.2f}+/-{np.std(atks, ddof=1):4.2f} | HamDiv={np.mean(divs):.4f}"
                )
        with (tbl_dir / "part_b_bonus_n64.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"N=64 bonus finished in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()