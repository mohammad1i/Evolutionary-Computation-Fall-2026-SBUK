# Evolutionary Computation — Homework 3

### Advanced Topics and Operators in Genetic Algorithms: Conceptual Questions and Design Tasks

![Type](https://img.shields.io/badge/type-theory%20assignment-blue)
![Questions](https://img.shields.io/badge/typed-Q1%E2%80%93Q20%20%7C%20D1%E2%80%93D4-success)
![Language](https://img.shields.io/badge/answers-Persian-informational)
![Code](https://img.shields.io/badge/code-none-lightgrey)

Typed solutions to the third homework of the Evolutionary Computation course. The assignment covers advanced GA topics from lecture slides 84–147: premature convergence, selection pressure, fitness scaling, rank-based and tournament selection, binary and real-coded crossover operators, non-uniform mutation, and replacement strategies.

| | |
|---|---|
| **Course** | Evolutionary Computation — Dr. Mahdi Eftekhari (TA: M. H. Shamsipour) |
| **Author** | Mohammad Mahdi Mohammadi (Student ID: 404562061) |
| **Term** | Fall 2026 (Azar 1405) |

---

## Table of Contents

1. [Overview](#overview)
2. [Topics Covered](#topics-covered)
3. [Key Takeaways](#key-takeaways)
4. [Project Structure](#project-structure)
5. [Sources](#sources)
6. [Limitations](#limitations)
7. [Author](#author)
8. [Disclaimer](#disclaimer)

---

## Overview

This assignment is purely theoretical, so the repository contains no code and nothing to run.

| Part | Content | Items | Format in this repo |
|:---:|---|:---:|---|
| **1** | Conceptual questions | Q1–Q20 | Typed (PDF, Persian) |
| **2** | Analytical problems (numerical computation and derivations) | P1–P18 | Handwritten, **not included** |
| **3** | Design and critical-thinking tasks | D1–D4 | Typed (PDF, Persian) |

> **Note:** The analytical problems (P1–P18) were solved **by hand** and submitted as a handwritten document for the course. That handwritten file is **not included in this repository**; only the typed parts (Q1–Q20 and D1–D4) are uploaded.

The assignment convention is maximization with a population of size *N*, unless stated otherwise.

---

## Topics Covered

| Items | Topic |
|---|---|
| Q1, Q2, Q3 | Premature convergence, loss of diversity, selection pressure, exploration vs. exploitation, escaping stagnation |
| Q4, Q5 | Weaknesses of roulette wheel selection; SUS and why it does not fix them |
| Q6–Q9 | Fitness scaling: linear scaling, sigma truncation, Boltzmann selection |
| Q10, Q11 | Rank-based selection (linear and exponential) and tournament selection |
| Q12–Q14 | Fitness-based uniform crossover, mask-based crossover, multi-parent crossover |
| Q15–Q18 | Real-coded crossover: arithmetic (convex, affine, linear), direction-based, BLX-α, SBX |
| Q19 | Uniform vs. non-uniform (dynamic) mutation |
| Q20 | Replacement strategies: generational, steady-state, elitism, crowding |
| P1–P18 | Numerical problems on the operators above (handwritten) |
| D1 | Designing a full exploration-to-exploitation parameter schedule for a real-coded GA |
| D2 | Diagnosing a run whose fitness diversity collapses early |
| D3 | Choosing a crossover operator for three problem types |
| D4 | Why no fixed parameter set works for all problems |

---

## Key Takeaways

- **Selection pressure, diversity and convergence are coupled.** Higher selection pressure reduces diversity and raises the risk of premature convergence. The slides measure selection pressure by the time for the population to converge to its best member under selection alone.
- **Exploration and exploitation swap roles at stagnation.** Normally crossover and mutation explore and selection exploits. Once the population has converged, crossover mostly recombines near-identical parents, so mutation is the main source of new material (Q2, Q3).
- **Roulette wheel selection fails in both phases.** Early, a few outstanding individuals take over the pool (pressure too high). Late, similar fitness values make selection almost random (pressure too low). SUS only reduces sampling variance and does not remove these problems (Q4, Q5).
- **Scaling and ranking control pressure differently.** Sigma truncation and Boltzmann selection rescale fitness (Boltzmann acts like an annealing schedule). Rank-based and tournament selection depend only on ordering, so they do not depend on the fitness scale (Q6–Q11).
- **Operator choice depends on the problem.** For example, fitness-based crossover favors exploitation and pairs with a higher mutation rate. Direction-based crossover and BLX-α suit continuous problems with narrow valleys. Crowding or fitness sharing helps multimodal problems (D3).
- **Dynamic parameter control is preferable to fixed settings.** Start with low selection pressure, large mutation steps and wide crossover, then tighten selection and shrink the steps toward the end (D1, D4).

---

## Project Structure

```text
.
├── README.md
├── EC-HW3.pdf                      # assignment statement (questions)
└── Typed_Answer_Q1-Q20_D1-D4.pdf   # typed answers (Persian): Q1–Q20 and D1–D4
```

File names may differ slightly in the actual repository; adjust the paths above to match.

---

## Sources

- Course lecture slides 84–162 (Evolutionary Computation, Persian).
- A. E. Eiben and J. E. Smith, *Introduction to Evolutionary Computing*, 2nd ed., Springer, 2015 (Chapters 2–5).
- *Genetic Algorithm* (Persian textbook), Shahid Bahonar University of Kerman Press.

---

## Limitations

- The analytical problems (P1–P18) were solved by hand and submitted as a handwritten document. They were intentionally **not uploaded** to GitHub, so they are not part of this repository.
- The typed answers are written in Persian, so formulas and terminology follow the lecture slides.
- Answers follow the course slides, supplemented by the Eiben & Smith textbook where the slides are brief. Some points are the author's own reasoning rather than a direct statement from the slides.

---

## Author

**Mohammad Mahdi Mohammadi** — Student ID: 404562061 · [GitHub: @mohammad1i](https://github.com/mohammad1i)

Developed as Homework 3 of the *Evolutionary Computation* course (Fall 2026).

- **Instructor:** Dr. Mahdi Eftekhari
- **Teaching Assistant:** M. H. Shamsipour

---

## Disclaimer

This repository contains student homework solutions, shared for reference. If you are taking this course, please write your own solutions.
