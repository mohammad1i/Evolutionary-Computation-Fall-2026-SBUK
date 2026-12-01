from __future__ import annotations

import math
from typing import Any, Callable
import numpy as np

from src.ga_real import BetaController, RunRecord
from src.metrics import hamming_diversity, selection_intensity
from src.selection import SelectorFn


def bits_per_queen(N: int) -> int:
    if N < 4:
        raise ValueError(f"N-Queens requires N >= 4, got {N}.")
    return int(math.ceil(math.log2(N)))


def gray_to_binary_int(gray: np.ndarray, n_bits: int) -> np.ndarray:
    """Vectorized Gray-code integer to standard binary integer conversion."""
    b = gray.copy()
    shift = 1
    while shift < n_bits:
        b ^= b >> shift
        shift <<= 1
    return b


def decode_nqueens(
    pop_bits: np.ndarray,
    N: int,
    encoding: str = "binary",
) -> np.ndarray:
    """Decode bit matrix (mu, N*b) into column matrix (mu, N) in {0, ..., N-1}.

    Uses modulo-N repair for non-power-of-two N.
    """
    b = bits_per_queen(N)
    arr = np.asarray(pop_bits, dtype=np.uint8)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or arr.shape[1] != N * b:
        raise ValueError(f"Expected shape (mu, {N * b}), got {arr.shape}.")

    reshaped = arr.reshape(arr.shape[0], N, b)
    powers = (1 << np.arange(b - 1, -1, -1, dtype=np.int64))
    vals = np.sum(reshaped * powers, axis=2, dtype=np.int64)

    if encoding == "gray":
        vals = gray_to_binary_int(vals, b)
    elif encoding != "binary":
        raise ValueError(f"Unknown encoding '{encoding}'; use 'binary' or 'gray'.")

    cols = vals % N  # modulo-N repair (no-op when N is a power of two)
    return cols[0] if is_1d else cols


def nqueens_conflicts(cols: np.ndarray, N: int) -> np.ndarray:
    """Vectorized O(N) attacking-pair counter per individual.

    cols: shape (mu, N) with entries in {0, ..., N-1}.
    Returns: shape (mu,) int64 array of attacking pairs A(c).
    """
    c = np.asarray(cols, dtype=np.int64)
    is_1d = c.ndim == 1
    if is_1d:
        c = c[np.newaxis, :]
    mu, n_cols = c.shape
    if n_cols != N:
        raise ValueError(f"Expected {N} columns, got {n_cols}.")

    rows = np.arange(N, dtype=np.int64)[np.newaxis, :]  # (1, N)
    n_diag = 2 * N - 1

    # Column counts via flat bincount: strictly O(mu * N)
    col_off = (np.arange(mu, dtype=np.int64) * N)[:, np.newaxis]
    col_cnt = np.bincount((col_off + c).ravel(), minlength=mu * N).reshape(mu, N)

    # Diagonal counts: d1 = r - c + (N - 1), d2 = r + c, both in [0, 2N - 2]
    diag_off = (np.arange(mu, dtype=np.int64) * n_diag)[:, np.newaxis]
    d1 = rows - c + (N - 1)
    d2 = rows + c
    d1_cnt = np.bincount((diag_off + d1).ravel(), minlength=mu * n_diag).reshape(mu, n_diag)
    d2_cnt = np.bincount((diag_off + d2).ravel(), minlength=mu * n_diag).reshape(mu, n_diag)

    attacks = (
        np.sum(col_cnt * (col_cnt - 1), axis=1, dtype=np.int64)
        + np.sum(d1_cnt * (d1_cnt - 1), axis=1, dtype=np.int64)
        + np.sum(d2_cnt * (d2_cnt - 1), axis=1, dtype=np.int64)
    ) // 2
    return int(attacks[0]) if is_1d else attacks


def nqueens_fitness(
    pop_bits: np.ndarray,
    N: int,
    encoding: str = "binary",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (phi, attacks), where phi = C(N, 2) - attacks."""
    cols = decode_nqueens(pop_bits, N, encoding=encoding)
    attacks = nqueens_conflicts(cols, N)
    phi_opt = N * (N - 1) // 2
    phi = phi_opt - attacks
    return phi, attacks


def one_point_crossover(
    parents: np.ndarray,
    pc: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized one-point crossover on paired binary parents (2*n_pairs, L)."""
    n_pairs = parents.shape[0] // 2
    L = parents.shape[1]
    p1 = parents[0 : 2 * n_pairs : 2]
    p2 = parents[1 : 2 * n_pairs : 2]

    pair_mask = rng.random(n_pairs) < pc
    cuts = rng.integers(1, L, size=n_pairs)
    bit_pos = np.arange(L)[np.newaxis, :]
    swap_mask = pair_mask[:, np.newaxis] & (bit_pos >= cuts[:, np.newaxis])

    c1 = np.where(swap_mask, p2, p1)
    c2 = np.where(swap_mask, p1, p2)

    offspring = np.empty((2 * n_pairs, L), dtype=np.uint8)
    offspring[0::2] = c1
    offspring[1::2] = c2
    return offspring


def uniform_crossover(
    parents: np.ndarray,
    pc: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized uniform crossover on paired binary parents (2*n_pairs, L)."""
    n_pairs = parents.shape[0] // 2
    L = parents.shape[1]
    p1 = parents[0 : 2 * n_pairs : 2]
    p2 = parents[1 : 2 * n_pairs : 2]

    pair_mask = rng.random(n_pairs) < pc
    swap_mask = pair_mask[:, np.newaxis] & (rng.random((n_pairs, L)) < 0.5)

    c1 = np.where(swap_mask, p2, p1)
    c2 = np.where(swap_mask, p1, p2)

    offspring = np.empty((2 * n_pairs, L), dtype=np.uint8)
    offspring[0::2] = c1
    offspring[1::2] = c2
    return offspring


def bit_flip_mutation(
    offspring: np.ndarray,
    pm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized bit-flip mutation with probability pm per bit."""
    flips = (rng.random(offspring.shape) < pm).astype(np.uint8)
    return offspring ^ flips


def format_board_ascii(cols: np.ndarray) -> str:
    """Render N-Queens column vector as an ASCII board."""
    N = len(cols)
    lines = []
    for r in range(N):
        row_chars = ["Q" if c == cols[r] else "." for c in range(N)]
        lines.append(" ".join(row_chars))
    return "\n".join(lines)


def ga_binary(
    N: int,
    selection_fn: SelectorFn,
    weight_fn: Callable[..., Any] | None = None,
    beta_controller: BetaController | None = None,
    *,
    crossover_type: str = "one_point",
    encoding: str = "binary",
    mu: int = 100,
    g_max: int = 200,
    max_evals: int = 200_000,
    seed: int = 0,
    pc: float = 0.9,
    pm: float | None = None,
    elitism: int = 1,
    track_metrics: bool = True,
    selector_name: str | None = None,
) -> RunRecord:
    """Run vectorized binary-coded GA for N-Queens (Parts B & D).

    In Part B (weight_fn=None, beta_controller=None), uses w_i = phi_i.
    In Part D (beta_controller provided), passes attacking pairs A(c) >= 0 as cost
    to weight_fn(attacks, beta) since z_i = (A_i - mean(A))/s_A = -(phi_i - mean(phi))/s_phi.
    best_error stores the minimum number of attacking pairs A(c) (0 at optimum).
    best_solution stores the decoded column vector of shape (N,).
    """
    if mu <= elitism or elitism < 0:
        raise ValueError(f"Invalid mu={mu}, elitism={elitism}.")
    if crossover_type == "one_point":
        xover_fn = one_point_crossover
    elif crossover_type == "uniform":
        xover_fn = uniform_crossover
    else:
        raise ValueError(f"Unknown crossover_type '{crossover_type}'.")

    b = bits_per_queen(N)
    L = N * b
    phi_opt = N * (N - 1) // 2
    if pm is None:
        pm = 1.0 / float(L)

    sel_name = selector_name or getattr(selection_fn, "__name__", "custom")
    ctrl_name = beta_controller.name if beta_controller is not None else "none"

    rng_init = np.random.default_rng(seed)
    rng_evo = np.random.default_rng(seed + 100_000)

    if beta_controller is not None:
        beta_controller.reset(g_max)

    pop = rng_init.integers(0, 2, size=(mu, L), dtype=np.uint8)
    init_eval_count = min(mu, max_evals)
    attacks = np.full(mu, phi_opt, dtype=np.int64)
    phi = np.zeros(mu, dtype=np.int64)
    phi[:init_eval_count], attacks[:init_eval_count] = nqueens_fitness(
        pop[:init_eval_count], N, encoding=encoding
    )
    n_evals = init_eval_count

    best_idx = int(np.argmin(attacks))
    best_attacks = int(attacks[best_idx])
    best_bits = pop[best_idx].copy()

    hist_best = [float(best_attacks)]
    hist_mean = [float(np.mean(attacks[:init_eval_count]))]
    hist_div = [hamming_diversity(pop)] if track_metrics else []
    hist_intensity: list[float] = []
    hist_beta: list[float] = []

    n_offspring = mu - elitism
    m_parents = 2 * ((n_offspring + 1) // 2)

    n_gens = 0
    if best_attacks == 0:
        stop_reason = "solution_found"
    elif n_evals >= max_evals:
        stop_reason = "evaluation_limit"
    else:
        stop_reason = "generation_limit"

        for gen in range(g_max):
            if n_evals >= max_evals:
                stop_reason = "evaluation_limit"
                break

            prev_best_cost = float(best_attacks)
            attacks_f = attacks.astype(np.float64)

            if beta_controller is not None:
                if weight_fn is None:
                    raise ValueError("weight_fn is required when beta_controller is provided.")
                beta = float(beta_controller.select_beta(gen))
                w_out = weight_fn(attacks_f, beta)
                hist_beta.append(beta)
            elif weight_fn is not None:
                w_out = weight_fn(attacks_f)
            else:
                # Part B default: w_i = phi_i >= 0
                w_out = phi.astype(np.float64)

            if isinstance(w_out, tuple):
                weights, z_scores = w_out
            else:
                weights = w_out
                z_scores = (attacks_f - float(np.mean(attacks_f))) / (
                    float(np.std(attacks_f)) + 1e-12
                )

            parent_idx = selection_fn(weights, m_parents, rng_evo)
            if track_metrics:
                hist_intensity.append(selection_intensity(z_scores, parent_idx))

            parents = pop[parent_idx]
            children = xover_fn(parents, pc, rng_evo)
            children = bit_flip_mutation(children, pm, rng_evo)

            remaining = max_evals - n_evals
            k_eval = min(n_offspring, remaining)
            children = children[:k_eval]
            child_phi, child_attacks = nqueens_fitness(children, N, encoding=encoding)
            n_evals += k_eval

            if elitism > 0:
                elite_idx = (
                    np.argpartition(attacks, elitism - 1)[:elitism]
                    if elitism > 1
                    else np.array([int(np.argmin(attacks))])
                )
                elites = pop[elite_idx].copy()
                elite_phi = phi[elite_idx].copy()
                elite_attacks = attacks[elite_idx].copy()
            else:
                elites = np.empty((0, L), dtype=np.uint8)
                elite_phi = np.empty(0, dtype=np.int64)
                elite_attacks = np.empty(0, dtype=np.int64)

            if k_eval == n_offspring:
                pop = np.vstack([elites, children]) if elitism > 0 else children
                phi = np.concatenate([elite_phi, child_phi]) if elitism > 0 else child_phi
                attacks = (
                    np.concatenate([elite_attacks, child_attacks])
                    if elitism > 0
                    else child_attacks
                )
            else:
                n_keep = mu - k_eval
                keep_idx = np.argpartition(attacks, n_keep - 1)[:n_keep]
                pop = np.vstack([pop[keep_idx], children])
                phi = np.concatenate([phi[keep_idx], child_phi])
                attacks = np.concatenate([attacks[keep_idx], child_attacks])

            best_idx = int(np.argmin(attacks))
            best_attacks = int(attacks[best_idx])
            best_bits = pop[best_idx].copy()

            if beta_controller is not None:
                beta_controller.update(gen, prev_best_cost, float(best_attacks))

            n_gens = gen + 1
            hist_best.append(float(best_attacks))
            hist_mean.append(float(np.mean(attacks)))
            if track_metrics:
                hist_div.append(hamming_diversity(pop))

            if best_attacks == 0:
                stop_reason = "solution_found"
                break
            if n_evals >= max_evals and n_gens < g_max:
                stop_reason = "evaluation_limit"
                break

    best_cols = decode_nqueens(best_bits, N, encoding=encoding)
    return RunRecord(
        seed=seed,
        problem=f"nqueens_{N}_{crossover_type}_{encoding}",
        dim=N,
        selector=sel_name,
        controller=ctrl_name,
        mu=mu,
        g_max=g_max,
        max_evals=max_evals,
        best_error=float(best_attacks),
        best_solution=best_cols,
        stop_reason=stop_reason,
        n_evals=n_evals,
        n_gens=n_gens,
        history_best_error=np.asarray(hist_best, dtype=np.float64),
        history_mean_error=np.asarray(hist_mean, dtype=np.float64),
        history_diversity=np.asarray(hist_div, dtype=np.float64),
        history_selection_intensity=np.asarray(hist_intensity, dtype=np.float64),
        history_beta=np.asarray(hist_beta, dtype=np.float64),
    )