# Evolutionary Computation: Course Assignments

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

Solutions to the assignments of the **Evolutionary Computation** course. Each assignment lives in its own self-contained folder with its own `README.md` (and, for the programming assignments, code and tests). The written reports are in Persian.

| | |
|---|---|
| **Course** | Evolutionary Computation (Fall 2026) |
| **Instructor** | Dr. M. Eftekhari |
| **Teaching Assistant** | M.H. Shamsipour |
| **Author** | Mohammad Mahdi Mohammadi (`404562061`) |

---

## Assignments

| # | Folder | Topic | Status |
|---|--------|-------|--------|
| 1 | [`ec_hw1/`](./ec_hw1) | Maximum quantization error of binary-encoded variables: proof, numerical validation, visualisation | Completed |
| 2 | [`ec_hw2/`](./ec_hw2) | Vectorised real-/binary-coded GAs, RWS vs. SUS (theory and experiments), Bitter-Lesson study of selection-pressure control | Completed |
| 3 | [`ec_hw3/`](./ec_hw3) | Advanced GA topics and operators: conceptual questions (Q1–Q20) and design tasks (D1–D4), theory only | Completed (typed parts; handwritten part not uploaded) |

## Repository Structure

```text
Evolutionary-Computation-Fall-2026-SBUK/
├── ec_hw1/                   # quantization_error.py, Figure_1.png, README.md
├── ec_hw2/                   # src/, experiments/, tests/, results/, report/, run_all.py, README.md
├── ec_hw3/                   # assignment PDF, typed answers PDF (Persian), README.md
├── .gitignore
└── README.md
```

## Getting Started

```bash
git clone https://github.com/mohammad1i/Evolutionary-Computation-Fall-2026-SBUK.git
cd Evolutionary-Computation-Fall-2026-SBUK
pip install numpy scipy matplotlib
```

Requirements: Python 3.8+ for HW1 (`numpy`, `matplotlib`) and Python 3.10+ for HW2 (`numpy`, `scipy`, `matplotlib`). HW3 is theory only and needs no code or dependencies.

---

## Assignment 1: Quantization Error in Binary Encoding

**Task:** a continuous variable $x \in [x^{lo}, x^{hi}]$ encoded with $L$ bits has $2^L$ levels. The quantization step is $q = \frac{x^{hi}-x^{lo}}{2^L}$, and rounding to the nearest level gives a maximum error of half a step:

$$\Delta = \frac{q}{2} = \frac{x^{hi}-x^{lo}}{2^{L+1}}$$

The alternative formula with denominator $2^{L-1}$ is **incorrect**: it equals $4\Delta = 2q$, more than the whole distance between two levels, while rounding can never exceed $q/2$.

**Example** ($x \in [-10, 25]$, $L = 4$):

| Quantity | Value |
|----------|-------|
| Step $q = 35/2^4$ | 2.1875 |
| Max error $\Delta = 35/2^5$ (analytical = empirical) | **1.09375** |
| Incorrect $\Delta' = 35/2^3$ | 4.375 (invalid) |

**Implementation** (Python, NumPy, Matplotlib): mid-point levels are built for the 16 sub-intervals, 16,385 dense points (a power-of-two grid, so boundary points are exact) are quantized with broadcasting, and the empirical maximum error is compared to the analytical value with `np.isclose`. The output is a printed comparison table plus a two-panel figure (staircase and absolute-error saw-tooth) saved as `Figure_1.png` (300 dpi).

```bash
cd ec_hw1
python quantization_error.py
```

---

## Assignment 2: GAs, Selection Theory and the Bitter Lesson

Everything is implemented from scratch (no DEAP, pymoo, or PyGAD) with vectorised NumPy populations; SciPy is used only for the Wilcoxon rank-sum test (Holm-corrected, $\alpha = 0.05$). All results come from 30 independent runs (seeds 0–29) with identical initial populations across methods.

| Part | Content | Key findings |
|------|---------|--------------|
| **A** | Real-coded GA (SBX, Gaussian mutation) on Sphere, Rosenbrock, Rastrigin, Ackley; RWS vs. SUS | SUS has lower spread (e.g., Rosenbrock worst error 10.76 vs. 62.54) and is significantly better on Sphere $n=30$ (Holm $p = 1.04\times10^{-3}$). No run reached $10^{-4}$: the 200-generation cap and the vanishing pressure of the inverse fitness mapping. |
| **B** | Binary-coded GA for N-Queens ($N = 8, 12, 16, 32$; bonus: Gray code, $N = 64$) | No significant RWS/SUS difference in final conflicts, but SUS keeps higher Hamming diversity. One-point crossover beats uniform for $N \ge 12$. 0% success for $N \ge 16$ because raw proportional fitness gives almost no selection pressure. |
| **C** | Proofs and Monte Carlo verification ($10^5$ trials) | RWS and SUS are unbiased ($\mathbb{E}[n_i] = Mp_i$). RWS variance is $Mp_i(1-p_i)$; SUS has minimal variance ($\le 0.25$). The best individual is lost with probability $0.98^{100} \approx 13.3\%$ in RWS vs. exactly 0 in SUS. The inverse mapping $1/(1+\Delta)$ is not scale-invariant and loses pressure near convergence. |
| **D** | Selection pressure vs. computation: Boltzmann weights, controllers H1 (fixed $\beta$), H2 (linear schedule), G (UCB1 bandit), at $\mu = 100/500/2500$ | Optimal $\beta$ grows with population size. G beats the hand-tuned H1 only on Ackley, where the manual calibration expires; H1 keeps its lead on Rastrigin and Rosenbrock. Five independent restarts (5×500) significantly beat one large population (1×2500) on all continuous problems. A $\beta$-PBT controller is proposed (not evaluated). |

**Pre-registered predictions (D1):** both were not confirmed under the pre-registered criteria. (a) The H1–G gap shrank only on Ackley. (b) The RWS/SUS gap was not systematically larger at small populations.

**Reproduce:**

```bash
cd ec_hw2
python run_all.py --workers 6      # all experiments, tables, and figures
python run_all.py --plots-only     # rebuild plots/tables from saved data
python -m tests.test_selection     # unit tests (one module per component in tests/)
```

**Limitations:** fixed $G_{max} = 200$ at all compute levels, fixed Gaussian mutation step, and $\beta$-PBT not evaluated empirically.

---

## Assignment 3: Advanced Topics and Operators in Genetic Algorithms

A purely theoretical assignment based on lecture slides 84–147: 20 conceptual questions (Q1–Q20), 18 analytical problems (P1–P18) and 4 design / critical-thinking tasks (D1–D4). There is no code to run. The typed answers are in Persian.

> **Note:** The analytical problems (P1–P18) were solved **by hand** and submitted as a handwritten document for the course. That handwritten file is **not included in this repository**; only the typed parts (Q1–Q20 and D1–D4) are uploaded.

| Part | Content | Format in this repo |
|------|---------|---------------------|
| **Q1–Q20** | Premature convergence and diversity, exploration vs. exploitation, roulette wheel vs. SUS, fitness scaling (linear, sigma truncation, Boltzmann), rank-based and tournament selection, fitness-based / mask-based / multi-parent crossover, arithmetic, direction-based, BLX-α and SBX crossover, non-uniform mutation, replacement strategies | Typed (PDF) |
| **P1–P18** | Numerical problems on the operators above (selection probabilities, scaling, ranking derivations, SUS, SBX, non-uniform mutation, elitism, crowding) | Handwritten, **not included** |
| **D1–D4** | Parameter-schedule design, diagnosing a failing run, choosing operators by problem type, why dynamic parameter control is needed | Typed (PDF) |

**Key takeaways:**

- Selection pressure, diversity and convergence are coupled: more pressure means less diversity and a higher risk of premature convergence.
- Crossover and mutation normally explore while selection exploits, but once the population has stagnated, crossover mostly recombines near-identical parents and mutation becomes the main source of new material.
- Roulette selection fails in both phases (too much pressure early, almost none late), and SUS only reduces sampling variance. Scaling (sigma truncation, Boltzmann) and ordering-based methods (rank, tournament) control pressure more directly.
- No fixed parameter set suits all problems, so a schedule that moves from exploration (low pressure, large steps) to exploitation (high pressure, small steps) is preferred.

See [`ec_hw3/README.md`](./ec_hw3/README.md) for the full breakdown.

---

## Author

GitHub: [@mohammad1i](https://github.com/mohammad1i)

> This repository contains student homework solutions, shared for reference. If you are taking this course, please write your own solutions.
