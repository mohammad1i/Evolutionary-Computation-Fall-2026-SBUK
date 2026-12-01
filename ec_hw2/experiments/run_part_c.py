from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

from src.selection import select_rws, select_sus


def run_part_c(out_dir: Path, n_trials: int = 100_000, seed: int = 2026) -> None:
    tbl_dir = out_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    # --- C5 ---
    weights = np.array([0.0, 1.0, 3.0, 4.0, 11.0, 13.0], dtype=np.float64)
    mu = weights.size
    M = 8
    p = weights / np.sum(weights)
    mp = M * p
    theo_var_rws = mp * (1.0 - p)
    frac = mp - np.floor(mp)
    theo_var_sus = frac * (1.0 - frac)

    rng_rws = np.random.default_rng(seed)
    rng_sus = np.random.default_rng(seed)
    counts_rws = np.empty((n_trials, mu), dtype=np.int32)
    counts_sus = np.empty((n_trials, mu), dtype=np.int32)
    for t in range(n_trials):
        counts_rws[t] = np.bincount(select_rws(weights, M, rng_rws), minlength=mu)
        counts_sus[t] = np.bincount(select_sus(weights, M, rng_sus), minlength=mu)

    c5_rows = []
    for i in range(mu):
        c5_rows.append(
            {
                "i": i,
                "p_i": float(p[i]),
                "M_p_i": float(mp[i]),
                "rws_mean": float(counts_rws[:, i].mean()),
                "sus_mean": float(counts_sus[:, i].mean()),
                "theo_rws_var": float(theo_var_rws[i]),
                "rws_var": float(counts_rws[:, i].var(ddof=1)),
                "theo_sus_var": float(theo_var_sus[i]),
                "sus_var": float(counts_sus[:, i].var(ddof=1)),
                "sus_min": int(counts_sus[:, i].min()),
                "sus_max": int(counts_sus[:, i].max()),
                "floor_mp": int(np.floor(mp[i])),
                "ceil_mp": int(np.ceil(mp[i])),
            }
        )
    with (tbl_dir / "part_c_c5.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(c5_rows[0].keys()))
        writer.writeheader()
        writer.writerows(c5_rows)

    # --- C3 ---
    mu3, M3, p_best = 100, 100, 0.02
    w3 = np.full(mu3, (1.0 - p_best) / (mu3 - 1), dtype=np.float64)
    w3[0] = p_best
    rng_r3 = np.random.default_rng(seed)
    rng_s3 = np.random.default_rng(seed)
    z_r = sum(1 for _ in range(n_trials) if not np.any(select_rws(w3, M3, rng_r3) == 0))
    z_s = sum(1 for _ in range(n_trials) if not np.any(select_sus(w3, M3, rng_s3) == 0))
    c3_rows = [
        {"method": "RWS", "empirical": z_r / n_trials, "theoretical": (1.0 - p_best) ** M3},
        {"method": "SUS", "empirical": z_s / n_trials, "theoretical": 0.0},
    ]
    with (tbl_dir / "part_c_c3.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(c3_rows[0].keys()))
        writer.writeheader()
        writer.writerows(c3_rows)
    print(f"Saved Part C verification tables under {tbl_dir.resolve()}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part C empirical verification.")
    parser.add_argument("--n-trials", type=int, default=100_000)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_part_c(args.out_dir, n_trials=args.n_trials)


if __name__ == "__main__":
    main()