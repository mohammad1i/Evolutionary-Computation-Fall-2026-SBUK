from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol
import numpy as np

from src.benchmarks import BENCHMARKS, BenchmarkSpec
from src.metrics import euclidean_diversity, selection_intensity
from src.selection import SelectorFn, inverse_fitness_weights


class BetaController(Protocol):
    name: str

    def reset(self, g_max: int) -> None: ...
    def select_beta(self, gen: int) -> float: ...
    def update(self, gen: int, prev_best_cost: float, curr_best_cost: float) -> None: ...


@dataclass
class RunRecord:
    seed: int
    problem: str
    dim: int
    selector: str
    controller: str
    mu: int
    g_max: int
    max_evals: int
    best_error: float
    best_solution: np.ndarray
    stop_reason: str  # "generation_limit" | "evaluation_limit" | "solution_found"
    n_evals: int
    n_gens: int
    history_best_error: np.ndarray
    history_mean_error: np.ndarray
    history_diversity: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    history_selection_intensity: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    history_beta: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    def to_summary_dict(self, success_tol: float = 1e-4) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "dim": self.dim,
            "selector": self.selector,
            "controller": self.controller,
            "mu": self.mu,
            "seed": self.seed,
            "best_error": self.best_error,
            "stop_reason": self.stop_reason,
            "n_evals": self.n_evals,
            "n_gens": self.n_gens,
            "success": int(self.best_error < success_tol),
        }

    def to_json_dict(self) -> dict[str, Any]:
        d = self.to_summary_dict()
        d["g_max"] = self.g_max
        d["max_evals"] = self.max_evals
        d["history_best_error"] = self.history_best_error.tolist()
        d["history_mean_error"] = self.history_mean_error.tolist()
        if self.history_diversity.size > 0:
            d["history_diversity"] = self.history_diversity.tolist()
        if self.history_selection_intensity.size > 0:
            d["history_selection_intensity"] = self.history_selection_intensity.tolist()
        if self.history_beta.size > 0:
            d["history_beta"] = self.history_beta.tolist()
        return d


def sbx_crossover(
    parents: np.ndarray,
    lo: float,
    hi: float,
    pc: float,
    eta_c: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized Simulated Binary Crossover (Deb & Agrawal, 1995) on paired parents.

    parents: shape (2 * n_pairs, n) -> returns offspring of same shape.
    """
    n_pairs = parents.shape[0] // 2
    n = parents.shape[1]
    p1 = parents[0 : 2 * n_pairs : 2]
    p2 = parents[1 : 2 * n_pairs : 2]

    c1 = p1.copy()
    c2 = p2.copy()

    pair_mask = rng.random(n_pairs) < pc
    if np.any(pair_mask):
        # Per-gene crossover probability 0.5 on crossed pairs (standard SBX)
        gene_mask = pair_mask[:, np.newaxis] & (rng.random((n_pairs, n)) < 0.5)
        u = np.clip(rng.random((n_pairs, n)), 1e-15, 1.0 - 1e-15)
        exp = 1.0 / (eta_c + 1.0)
        beta_q = np.where(u <= 0.5, (2.0 * u) ** exp, (1.0 / (2.0 * (1.0 - u))) ** exp)

        child1 = 0.5 * ((1.0 + beta_q) * p1 + (1.0 - beta_q) * p2)
        child2 = 0.5 * ((1.0 - beta_q) * p1 + (1.0 + beta_q) * p2)

        # Random per-gene swap prevents positional bias when truncating odd offspring
        swap = rng.random((n_pairs, n)) < 0.5
        new_c1 = np.where(swap, child2, child1)
        new_c2 = np.where(swap, child1, child2)

        c1 = np.where(gene_mask, new_c1, p1)
        c2 = np.where(gene_mask, new_c2, p2)

    offspring = np.empty((2 * n_pairs, n), dtype=np.float64)
    offspring[0::2] = c1
    offspring[1::2] = c2
    return np.clip(offspring, lo, hi)


def gaussian_mutation(
    offspring: np.ndarray,
    lo: float,
    hi: float,
    pm: float,
    sigma_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized Gaussian mutation with sigma = sigma_frac * (hi - lo), clipped to [lo, hi]."""
    sigma = sigma_frac * (hi - lo)
    mask = rng.random(offspring.shape) < pm
    if np.any(mask):
        noise = rng.normal(0.0, sigma, size=offspring.shape)
        offspring = np.where(mask, offspring + noise, offspring)
    return np.clip(offspring, lo, hi)


def ga_real(
    problem: str | BenchmarkSpec,
    selection_fn: SelectorFn,
    weight_fn: Callable[..., Any] = inverse_fitness_weights,
    beta_controller: BetaController | None = None,
    *,
    dim: int = 10,
    mu: int = 100,
    g_max: int = 200,
    max_evals: int | None = None,
    seed: int = 0,
    pc: float = 0.9,
    pm: float | None = None,
    eta_c: float = 15.0,
    sigma_frac: float = 0.1,
    elitism: int = 1,
    track_metrics: bool = False,
    selector_name: str | None = None,
) -> RunRecord:
    """Run vectorized real-coded GA with fair seed splitting (Rule 6)."""
    spec = BENCHMARKS[problem.lower()] if isinstance(problem, str) else problem
    if mu <= elitism or elitism < 0:
        raise ValueError(f"Invalid mu={mu}, elitism={elitism}.")
    if max_evals is None:
        max_evals = 10_000 * dim
    if pm is None:
        pm = 1.0 / float(dim)

    lo, hi = spec.bounds
    sel_name = selector_name or getattr(selection_fn, "__name__", "custom")
    ctrl_name = beta_controller.name if beta_controller is not None else "none"

    # Dedicated RNG for initial population guarantees identical gen-0 pop across methods
    rng_init = np.random.default_rng(seed)
    rng_evo = np.random.default_rng(seed + 100_000)

    if beta_controller is not None:
        beta_controller.reset(g_max)

    pop = rng_init.uniform(lo, hi, size=(mu, dim))
    init_eval_count = min(mu, max_evals)
    costs = np.full(mu, np.inf, dtype=np.float64)
    costs[:init_eval_count] = spec.func(pop[:init_eval_count])
    n_evals = init_eval_count

    best_idx = int(np.argmin(costs))
    best_cost = float(costs[best_idx])
    best_sol = pop[best_idx].copy()

    hist_best = [best_cost - spec.f_opt]
    hist_mean = [float(np.mean(costs[:init_eval_count])) - spec.f_opt]
    hist_div = [euclidean_diversity(pop, spec.bounds)] if track_metrics else []
    hist_intensity: list[float] = []
    hist_beta: list[float] = []

    n_offspring = mu - elitism
    m_parents = 2 * ((n_offspring + 1) // 2)  # even; equals mu when mu=100, elitism=1

    stop_reason = "evaluation_limit" if n_evals >= max_evals else "generation_limit"
    n_gens = 0

    for gen in range(g_max):
        if n_evals >= max_evals:
            stop_reason = "evaluation_limit"
            break

        prev_best_cost = best_cost

        # Compute selection weights (Parts A or D)
        if beta_controller is not None:
            beta = float(beta_controller.select_beta(gen))
            w_out = weight_fn(costs, beta)
            hist_beta.append(beta)
        else:
            w_out = weight_fn(costs)

        if isinstance(w_out, tuple):
            weights, z_scores = w_out
        else:
            weights = w_out
            z_scores = (costs - float(np.mean(costs))) / (float(np.std(costs)) + 1e-12)

        parent_idx = selection_fn(weights, m_parents, rng_evo)
        if track_metrics:
            hist_intensity.append(selection_intensity(z_scores, parent_idx))

        parents = pop[parent_idx]
        children = sbx_crossover(parents, lo, hi, pc, eta_c, rng_evo)
        children = gaussian_mutation(children, lo, hi, pm, sigma_frac, rng_evo)

        # Truncate to n_offspring and respect strict evaluation budget
        remaining = max_evals - n_evals
        k_eval = min(n_offspring, remaining)
        children = children[:k_eval]
        child_costs = spec.func(children)
        n_evals += k_eval

        # Generational replacement with elitism
        if elitism > 0:
            elite_idx = np.argpartition(costs, elitism - 1)[:elitism] if elitism > 1 else np.array([int(np.argmin(costs))])
            elites = pop[elite_idx].copy()
            elite_costs = costs[elite_idx].copy()
        else:
            elites = np.empty((0, dim), dtype=np.float64)
            elite_costs = np.empty(0, dtype=np.float64)

        if k_eval == n_offspring:
            pop = np.vstack([elites, children]) if elitism > 0 else children
            costs = np.concatenate([elite_costs, child_costs]) if elitism > 0 else child_costs
        else:
            # Partial final generation due to evaluation budget: retain best fill from current pop
            n_keep = mu - k_eval
            keep_idx = np.argpartition(costs, n_keep - 1)[:n_keep]
            pop = np.vstack([pop[keep_idx], children])
            costs = np.concatenate([costs[keep_idx], child_costs])

        best_idx = int(np.argmin(costs))
        best_cost = float(costs[best_idx])
        best_sol = pop[best_idx].copy()

        if beta_controller is not None:
            beta_controller.update(gen, prev_best_cost, best_cost)

        n_gens = gen + 1
        hist_best.append(best_cost - spec.f_opt)
        hist_mean.append(float(np.mean(costs)) - spec.f_opt)
        if track_metrics:
            hist_div.append(euclidean_diversity(pop, spec.bounds))

        if n_evals >= max_evals and n_gens < g_max:
            stop_reason = "evaluation_limit"
            break

    return RunRecord(
        seed=seed,
        problem=spec.name.lower(),
        dim=dim,
        selector=sel_name,
        controller=ctrl_name,
        mu=mu,
        g_max=g_max,
        max_evals=max_evals,
        best_error=best_cost - spec.f_opt,
        best_solution=best_sol,
        stop_reason=stop_reason,
        n_evals=n_evals,
        n_gens=n_gens,
        history_best_error=np.asarray(hist_best, dtype=np.float64),
        history_mean_error=np.asarray(hist_mean, dtype=np.float64),
        history_diversity=np.asarray(hist_div, dtype=np.float64),
        history_selection_intensity=np.asarray(hist_intensity, dtype=np.float64),
        history_beta=np.asarray(hist_beta, dtype=np.float64),
    )