from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import numpy as np

from src.controllers import (
    BETA_GRID,
    COMPUTATION_LEVELS,
    BetaController,
    ComputationLevel,
    ConstantBetaController,
    LinearScheduleController,
    UCB1BetaController,
    boltzmann_weights_min,
)
from src.ga_binary import ga_binary
from src.ga_real import ga_real
from src.selection import select_rws, select_sus

ALL_PROBLEMS: tuple[str, ...] = ("rastrigin", "ackley", "rosenbrock", "nqueens_32")
ALL_LEVELS: tuple[str, ...] = ("S1", "S2", "S3")
ALL_SELECTORS: tuple[str, ...] = ("RWS", "SUS")


def beta_to_ctrl_name(beta: float) -> str:
    return f"fixed_{beta:g}"


ALL_CONTROLLERS: tuple[str, ...] = tuple(beta_to_ctrl_name(b) for b in BETA_GRID) + ("H2", "G")


@dataclass(frozen=True)
class RunTask:
    problem: str
    level: str
    selector: str
    controller: str
    seed: int
    mu: int
    g_max: int
    max_evals: int
    nq_crossover: str
    checkpoint_path: str


def checkpoint_file(
    base_dir: Path,
    problem: str,
    level: str,
    selector: str,
    controller: str,
    seed: int,
) -> Path:
    return (
        base_dir
        / "part_d"
        / "checkpoints"
        / problem
        / level
        / selector
        / controller
        / f"seed_{seed:02d}.json"
    )


def _build_controller(ctrl_name: str) -> BetaController:
    if ctrl_name.startswith("fixed_"):
        beta = float(ctrl_name.split("_", 1)[1])
        return ConstantBetaController(beta=beta, name=ctrl_name)
    if ctrl_name == "H2":
        return LinearScheduleController(beta_min=0.5, beta_max=4.0, name="H2")
    if ctrl_name == "G":
        return UCB1BetaController(arms=BETA_GRID, window=20, normalize="window_max", name="G")
    raise ValueError(f"Unknown controller '{ctrl_name}'.")


def _is_valid_checkpoint(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return "best_error" in data and "history_best_error" in data
    except (OSError, json.JSONDecodeError):
        return False


def _execute_task(task: RunTask) -> tuple[str, float, float]:
    """Top-level picklable worker function (Windows spawn-safe)."""
    t0 = time.perf_counter()
    sel_fn = select_rws if task.selector == "RWS" else select_sus
    ctrl = _build_controller(task.controller)

    if task.problem == "nqueens_32":
        rec = ga_binary(
            N=32,
            selection_fn=sel_fn,
            weight_fn=boltzmann_weights_min,
            beta_controller=ctrl,
            crossover_type=task.nq_crossover,
            encoding="binary",
            mu=task.mu,
            g_max=task.g_max,
            max_evals=task.max_evals,
            seed=task.seed,
            track_metrics=True,
            selector_name=task.selector,
        )
    else:
        rec = ga_real(
            problem=task.problem,
            selection_fn=sel_fn,
            weight_fn=boltzmann_weights_min,
            beta_controller=ctrl,
            dim=10,
            mu=task.mu,
            g_max=task.g_max,
            max_evals=task.max_evals,
            seed=task.seed,
            track_metrics=True,
            selector_name=task.selector,
        )

    payload = rec.to_json_dict()
    payload["problem"] = task.problem
    payload["level"] = task.level
    payload["controller"] = task.controller
    payload["nq_crossover"] = task.nq_crossover if task.problem == "nqueens_32" else ""

    out_path = Path(task.checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f".json.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp_path, out_path)

    dt = time.perf_counter() - t0
    label = f"{task.problem}/{task.level}/{task.selector}/{task.controller}/s{task.seed:02d}"
    return label, float(rec.best_error), dt


def _resolve_controllers(specs: list[str]) -> list[str]:
    resolved: list[str] = []
    for s in specs:
        if s == "all":
            resolved.extend(ALL_CONTROLLERS)
        elif s == "fixed":
            resolved.extend(beta_to_ctrl_name(b) for b in BETA_GRID)
        elif s in ALL_CONTROLLERS:
            resolved.append(s)
        else:
            raise ValueError(f"Unknown controller specifier '{s}'.")
    # Preserve order, deduplicate
    return list(dict.fromkeys(resolved))


def _load_default_nq_crossover(out_dir: Path) -> str:
    h1_meta = out_dir / "tables" / "part_d_h1_best_betas.json"
    if h1_meta.exists():
        with h1_meta.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if "nq_crossover" in data:
            return str(data["nq_crossover"])
    return "uniform"


def run_batch(
    *,
    problems: list[str],
    levels: list[str],
    selectors: list[str],
    controllers: list[str],
    seeds: list[int],
    out_dir: Path,
    workers: int,
    nq_crossover: str,
    level_overrides: dict[str, ComputationLevel] | None = None,
    quiet: bool = False,
) -> dict[str, int]:
    """Run all pending tasks with multiprocessing and checkpoint skipping."""
    lvl_map = level_overrides or COMPUTATION_LEVELS

    all_tasks: list[RunTask] = []
    pending_tasks: list[RunTask] = []
    for prob in problems:
        for lvl_name in levels:
            lvl = lvl_map[lvl_name]
            for sel in selectors:
                for ctrl in controllers:
                    for seed in seeds:
                        ckpt = checkpoint_file(out_dir, prob, lvl_name, sel, ctrl, seed)
                        task = RunTask(
                            problem=prob,
                            level=lvl_name,
                            selector=sel,
                            controller=ctrl,
                            seed=seed,
                            mu=lvl.mu,
                            g_max=lvl.g_max,
                            max_evals=lvl.max_evals,
                            nq_crossover=nq_crossover,
                            checkpoint_path=str(ckpt),
                        )
                        all_tasks.append(task)
                        if not _is_valid_checkpoint(ckpt):
                            pending_tasks.append(task)

    n_total = len(all_tasks)
    n_skipped = n_total - len(pending_tasks)
    n_pending = len(pending_tasks)

    if not quiet:
        print(
            f"Part D Runner | total={n_total} | skipped(ckpt)={n_skipped} | "
            f"pending={n_pending} | workers={workers} | nq_crossover={nq_crossover}"
        )

    if n_pending == 0:
        return {"total": n_total, "skipped": n_skipped, "executed": 0}

    # Prevent BLAS/OpenMP thread oversubscription across worker processes
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_var] = "1"

    t_start = time.perf_counter()
    last_log = t_start
    completed = 0

    if workers <= 1:
        for task in pending_tasks:
            label, err, _ = _execute_task(task)
            completed += 1
            now = time.perf_counter()
            if not quiet and (completed == n_pending or now - last_log >= 5.0):
                elapsed = now - t_start
                eta = (elapsed / completed) * (n_pending - completed)
                print(
                    f"  [{completed:>4d}/{n_pending}] elapsed={elapsed:7.1f}s | "
                    f"ETA={eta:7.1f}s | last={label} (err={err:.3e})",
                    flush=True,
                )
                last_log = now
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_execute_task, task) for task in pending_tasks]
            for fut in as_completed(futures):
                label, err, _ = fut.result()
                completed += 1
                now = time.perf_counter()
                if not quiet and (completed == n_pending or now - last_log >= 5.0):
                    elapsed = now - t_start
                    eta = (elapsed / completed) * (n_pending - completed)
                    print(
                        f"  [{completed:>4d}/{n_pending}] elapsed={elapsed:7.1f}s | "
                        f"ETA={eta:7.1f}s | last={label} (err={err:.3e})",
                        flush=True,
                    )
                    last_log = now

    if not quiet:
        total_dt = time.perf_counter() - t_start
        print(f"Finished {completed} pending runs in {total_dt:.1f}s ({total_dt / 60.0:.2f} min).")

    return {"total": n_total, "skipped": n_skipped, "executed": completed}


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Part D multiprocessing runner with checkpoints.")
    parser.add_argument("--problems", nargs="+", default=list(ALL_PROBLEMS), choices=ALL_PROBLEMS)
    parser.add_argument("--levels", nargs="+", default=list(ALL_LEVELS), choices=ALL_LEVELS)
    parser.add_argument("--selectors", nargs="+", default=list(ALL_SELECTORS), choices=ALL_SELECTORS)
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=["all"],
        help="Specify 'all', 'fixed', or any subset of fixed_0.25..fixed_8, H2, G.",
    )
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--nq-crossover", type=str, default=None, choices=("one_point", "uniform"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    controllers = _resolve_controllers(args.controllers)
    nq_xo = args.nq_crossover or _load_default_nq_crossover(args.out_dir)

    run_batch(
        problems=args.problems,
        levels=args.levels,
        selectors=args.selectors,
        controllers=controllers,
        seeds=list(range(args.n_seeds)),
        out_dir=args.out_dir,
        workers=args.workers,
        nq_crossover=nq_xo,
    )


if __name__ == "__main__":
    main()