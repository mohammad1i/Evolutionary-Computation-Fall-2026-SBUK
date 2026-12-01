from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import numpy as np

from src.selection import boltzmann_weights


# ---------------------------------------------------------------------------
# Standardised Boltzmann weights (Part D, Equation 1)
# ---------------------------------------------------------------------------
def boltzmann_weights_min(
    costs: np.ndarray,
    beta: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (1) for minimisation: z_i = (f_i - mean) / (s + eps), w_i = exp(-beta * z_i)."""
    return boltzmann_weights(costs, beta, minimize=True, eps=eps)


def boltzmann_weights_nqueens(
    phi: np.ndarray,
    beta: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. (1) for N-Queens maximisation: z_i = -(phi_i - mean) / (s + eps), w_i = exp(-beta * z_i)."""
    return boltzmann_weights(phi, beta, minimize=False, eps=eps)


# ---------------------------------------------------------------------------
# Computation levels S1 / S2 / S3 (Part D, Section 4.3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ComputationLevel:
    name: str
    mu: int
    g_max: int = 200
    approx_evals: int = 20_000
    elitism: int = 1

    @property
    def max_evals(self) -> int:
        """Exact evaluations for g_max full generations (S1=19,900; S2=100,300; S3=502,300)."""
        return self.mu + self.g_max * (self.mu - self.elitism)


COMPUTATION_LEVELS: dict[str, ComputationLevel] = {
    "S1": ComputationLevel(name="S1", mu=100, g_max=200, approx_evals=20_000),
    "S2": ComputationLevel(name="S2", mu=500, g_max=200, approx_evals=100_000),
    "S3": ComputationLevel(name="S3", mu=2500, g_max=200, approx_evals=500_000),
}

BETA_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


# ---------------------------------------------------------------------------
# BetaController interface (next_beta(t, history)) + seamless GA adapter
# ---------------------------------------------------------------------------
@dataclass
class ControllerHistory:
    g_max: int
    gens: list[int] = field(default_factory=list)
    betas: list[float] = field(default_factory=list)
    prev_best_costs: list[float] = field(default_factory=list)
    curr_best_costs: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


class BetaController(ABC):
    """Base interface for Part D selection-pressure controllers (H1, H2, G, D6)."""

    name: str = "base"

    def __init__(self, name: str | None = None) -> None:
        if name is not None:
            self.name = name
        self._history = ControllerHistory(g_max=200)
        self._last_beta: float = 1.0

    def on_reset(self, g_max: int) -> None:
        """Optional hook for subclass state initialisation."""

    @abstractmethod
    def next_beta(self, t: int, history: ControllerHistory) -> float:
        """Choose selection-pressure exponent beta for generation t (0 <= t < g_max)."""

    def reset(self, g_max: int) -> None:
        self._history = ControllerHistory(g_max=g_max)
        self._last_beta = 1.0
        self.on_reset(g_max)

    def select_beta(self, gen: int) -> float:
        beta = float(self.next_beta(gen, self._history))
        self._last_beta = beta
        return beta

    def update(self, gen: int, prev_best_cost: float, curr_best_cost: float) -> None:
        reward = max(
            0.0,
            (prev_best_cost - curr_best_cost) / (abs(prev_best_cost) + 1e-12),
        )
        self._history.gens.append(gen)
        self._history.betas.append(self._last_beta)
        self._history.prev_best_costs.append(prev_best_cost)
        self._history.curr_best_costs.append(curr_best_cost)
        self._history.rewards.append(reward)


# ---------------------------------------------------------------------------
# H1: Hand-tuned constant beta
# ---------------------------------------------------------------------------
class ConstantBetaController(BetaController):
    """H1 (and fixed-beta grid runs): constant beta across all generations."""

    def __init__(self, beta: float, name: str = "H1") -> None:
        super().__init__(name=name)
        if not np.isfinite(beta) or beta < 0.0:
            raise ValueError(f"beta must be finite and >= 0, got {beta}.")
        self.beta = float(beta)

    def next_beta(self, t: int, history: ControllerHistory) -> float:
        return self.beta


# ---------------------------------------------------------------------------
# H2: Hand-designed linear schedule (explore first, exploit later)
# ---------------------------------------------------------------------------
class LinearScheduleController(BetaController):
    """H2: beta_t = beta_min + (beta_max - beta_min) * (t / G_max).

    Defaults (pre-registered in docs/h2_justification.md): beta_min=0.5, beta_max=4.0.
    """

    def __init__(
        self,
        beta_min: float = 0.5,
        beta_max: float = 4.0,
        name: str = "H2",
    ) -> None:
        super().__init__(name=name)
        if beta_min < 0.0 or beta_max < 0.0:
            raise ValueError("beta_min and beta_max must be non-negative.")
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)

    def next_beta(self, t: int, history: ControllerHistory) -> float:
        g_max = max(1, history.g_max)
        frac = min(max(float(t) / float(g_max), 0.0), 1.0)
        return self.beta_min + (self.beta_max - self.beta_min) * frac


# ---------------------------------------------------------------------------
# G: General, computation-driven controller (Sliding-Window UCB1)
# ---------------------------------------------------------------------------
class UCB1BetaController(BetaController):
    """G: Sliding-Window UCB1 (Auer et al., 2002) over discrete beta arms.

    Design choices:
    - Window size W = 20 generations (counts and mean rewards strictly over last W gens).
    - Arms with count == 0 in the current window are pulled first (deterministic order).
    - Reward normalisation: 'window_max' divides windowed rewards by max(window_rewards)
      when > 0 (mapping to [0, 1] while preserving 0 -> 0) so small late-generation
      relative improvements are not drowned out by the sqrt(2 ln N_W / n_a) bonus.
    - Credit assignment: reward r_t from generation t is attributed to beta_t chosen at t.
    """

    def __init__(
        self,
        arms: tuple[float, ...] = BETA_GRID,
        window: int = 20,
        c: float = math.sqrt(2.0),
        normalize: str = "window_max",
        name: str = "G",
    ) -> None:
        super().__init__(name=name)
        if len(arms) == 0:
            raise ValueError("arms must be non-empty.")
        if window < len(arms):
            raise ValueError(f"window ({window}) must be >= number of arms ({len(arms)}).")
        if normalize not in ("window_max", "none"):
            raise ValueError(f"Unknown normalize='{normalize}'; use 'window_max' or 'none'.")
        self.arms = tuple(float(a) for a in arms)
        self.window = int(window)
        self.c = float(c)
        self.normalize = normalize

    def next_beta(self, t: int, history: ControllerHistory) -> float:
        n_hist = len(history.rewards)
        start = max(0, n_hist - self.window)
        win_betas = history.betas[start:]
        win_rewards = history.rewards[start:]
        n_win = len(win_rewards)

        counts = [0] * len(self.arms)
        sums = [0.0] * len(self.arms)

        if self.normalize == "window_max" and n_win > 0:
            r_max = max(win_rewards)
            scale = r_max if r_max > 0.0 else 1.0
        else:
            scale = 1.0

        arm_index = {b: idx for idx, b in enumerate(self.arms)}
        for b, r in zip(win_betas, win_rewards):
            idx = arm_index.get(b)
            if idx is not None:
                counts[idx] += 1
                sums[idx] += r / scale

        # Pull any arm with zero samples in the active window first
        for idx, cnt in enumerate(counts):
            if cnt == 0:
                return self.arms[idx]

        # Standard UCB1 index on the active sliding window
        log_n = math.log(float(n_win))
        best_idx = 0
        best_score = -math.inf
        for idx in range(len(self.arms)):
            mean_r = sums[idx] / float(counts[idx])
            bonus = self.c * math.sqrt(log_n / float(counts[idx]))
            score = mean_r + bonus
            if score > best_score:
                best_score = score
                best_idx = idx
        return self.arms[best_idx]