import numpy as np
import matplotlib.pyplot as plt

# 1. Define the exercise parameters
x_lo = -10.0
x_hi = 25.0
L = 4

# 2. Analytical calculations
num_levels = 2**L
q = (x_hi - x_lo) / num_levels
delta_correct = (x_hi - x_lo) / (2 ** (L + 1))
delta_wrong = (x_hi - x_lo) / (2 ** (L - 1))

# 3. Build the 16 quantization levels (center of each sub-interval)
levels = x_lo + (np.arange(num_levels) + 0.5) * q

# 4. Generate continuous points and find the quantized value for each point
x_continuous = np.linspace(x_lo, x_hi, num_levels * 1024 + 1)
nearest_idx = np.argmin(np.abs(x_continuous[:, None] - levels), axis=1)
x_quantized = levels[nearest_idx]
errors = np.abs(x_continuous - x_quantized)

# 5. Create one figure with two vertically stacked plots sharing the x-axis
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True)

# Top plot: continuous value vs. quantization steps
ax1.plot(x_continuous, x_continuous, linestyle="--", color="gray", linewidth=1.2,
         label="Continuous value ($y = x$)")
ax1.plot(x_continuous, x_quantized, color="#1f77b4", linewidth=1.8,
         label="Quantized value ($\\hat{x}$, 4-bit)")
ax1.set_ylabel("Value")
ax1.set_title("4-Bit Uniform Quantization on $[-10, 25]$ ($q = 2.1875$)")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper left")

# Bottom plot: actual error curve vs. analytical bounds
ax2.plot(x_continuous, errors, color="#1f77b4", linewidth=1.5,
         label="Actual Error $|x - \\hat{x}|$")
ax2.axhline(delta_correct, color="#2ca02c", linestyle="--", linewidth=1.5,
            label=f"Correct $\\Delta_j = 35 / 2^5 = {delta_correct:.5f}$")
ax2.axhline(q, color="#ff7f0e", linestyle=":", linewidth=1.4,
            label=f"Step Size $q = 35 / 2^4 = {q:.4f}$")
ax2.axhline(delta_wrong, color="#d62728", linestyle="-.", linewidth=1.5,
            label=f"Wrong $\\Delta_j' = 35 / 2^3 = {delta_wrong:.3f}$")
ax2.set_xlabel("Continuous variable $x$")
ax2.set_ylabel("Absolute Error")
ax2.set_title("Quantization Error vs. Analytical Bounds")
ax2.set_ylim(-0.2, 5.9)
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="upper center", ncol=2, fontsize=9, frameon=True)

# 6. Adjust margins, save at print quality, and display
plt.tight_layout()
plt.savefig("quantization_error_hw1.png", dpi=300)
plt.show()