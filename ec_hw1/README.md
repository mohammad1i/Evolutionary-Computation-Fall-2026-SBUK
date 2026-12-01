# Quantization Error in Binary Encoding of a Continuous Variable

Assignment 1 for the Evolutionary Computation course (Shahid Bahonar University of Kerman, Fall 2026).

This repository verifies, analytically and numerically, the maximum quantization error when a continuous variable is encoded with a fixed number of bits, and shows why the formula with denominator `2^(L-1)` is incorrect.

## Problem

A continuous variable `x` in `[-10, 25]` is encoded with `L = 4` bits. The interval is split into `2^L = 16` equal cells, and each value is rounded to the nearest quantization level (the center of its cell).

## Result

```
q       = (x_hi - x_lo) / 2^L       = 35 / 16 = 2.1875     (step size)
Delta   = q / 2 = (x_hi - x_lo) / 2^(L+1) = 35 / 32 = 1.09375   (maximum error, correct)
Delta'  = (x_hi - x_lo) / 2^(L-1)   = 35 / 8  = 4.375      (incorrect)
```

The maximum error is half the step size, reached when a value lies exactly on a cell boundary. The incorrect formula gives 4 times the true maximum and twice the full step size, so it cannot be the maximum rounding error.

| Quantity | Value |
|---|---|
| Number of levels | 16 |
| Step size `q` | 2.1875 |
| Correct maximum error | 1.09375 |
| Empirical maximum error (16385 sample points) | 1.09375 |
| Incorrect formula | 4.375 |

![Quantization levels and error](Figure_1.png)

Top: continuous value versus 4-bit quantized value. Bottom: absolute error (peaks at 1.09375) compared with the correct bound, the step size `q`, and the incorrect bound.

## Files

| File | Description |
|---|---|
| `quantization_error.py` | Implementation and plotting |
| `Figure_1.png` | Figure used in the report |
| `Report.pdf` | Full report (in Persian) |

## How it works

1. Define `x_lo`, `x_hi`, `L` and compute `q`, `Delta`, `Delta'`.
2. Build the 16 levels at the cell centers: `x_lo + (k + 0.5) * q`.
3. Sample `16 * 1024 + 1` uniformly spaced points, so every cell boundary is included exactly.
4. Find the nearest level for each point with NumPy broadcasting and `argmin`.
5. Compute the absolute error and plot it against the analytical bounds.

## Usage

Requires Python 3.8+, `numpy` and `matplotlib`.

```bash
pip install numpy matplotlib
python quantization_error.py
```

The script saves `quantization_error_hw1.png` (300 dpi) and displays the plot. To skip the plot window, run with `MPLBACKEND=Agg`.

## Notes

- Plot titles, legend labels and the y-axis limits are hard-coded for `L = 4` and `[-10, 25]`; update them if you change the parameters.
- The result assumes levels at cell centers and rounding to the nearest level.

## Author

- Name: Mohammad Mahdi Mohammadi (404562061)
- GitHub: [@mohammad1i](https://github.com/mohammad1i)
- Instructor: Dr. Mehdi Eftekhari
- Teaching assistant: Mohammad Hossein Shamsipour

This repository is a student homework solution, shared for reference. If you are taking this course, please write your own solution.
