import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load the saved experimental history
data = pd.read_csv('adaptive_stepsize_history.csv')

methods = data['method'].unique()

palette = plt.cm.tab20.colors[::2] + plt.cm.tab20.colors[1::2]
colors = {method: palette[i % len(palette)] for i, method in enumerate(methods)}

# Create a folder for the plots
out = Path('plots')
out.mkdir(exist_ok=True)


# 1. Objective gap vs. iteration

plt.figure(figsize=(9, 5))

for method in methods:
    history = data[data['method'] == method]
    gap = history['objective_gap'].clip(lower=1e-12)

    plt.semilogy(history['iteration'], gap, label=method, color=colors[method])

plt.xlabel('Iteration')
plt.ylabel('Objective gap')
plt.title('Convergence by iteration')
plt.legend(ncol=2)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out / '01_gap_vs_iteration.png', dpi=200)
plt.close()


# 2. Objective gap vs. computational work

plt.figure(figsize=(9, 5))

for method in methods:
    history = data[data['method'] == method]
    gap = history['objective_gap'].clip(lower=1e-12)

    plt.semilogy(history['work'], gap, label=method, color=colors[method])

plt.xlabel('Objective and gradient evaluations')
plt.ylabel('Objective gap')
plt.title('Convergence by computational work')
plt.legend(ncol=2)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out / '02_gap_vs_work.png', dpi=200)
plt.close()


# 3. Adaptive step-size scaling

plt.figure(figsize=(9, 5))

for method in methods:
    # Show the decaying SGD schedules and omit the constant-rate SGD curves.
    if method in ('SGD', 'Mini-batch SGD'):
        continue

    history = data[data['method'] == method]

    # Only plot positive multipliers after iteration zero
    history = history[history['iteration'] > 0]
    history = history[history['scale_median'] > 0]

    plt.semilogy(
        history['iteration'],
        history['scale_median'],
        label=method,
         color=colors[method]
    )

plt.xlabel('Iteration')
plt.ylabel('Median coordinate-wise learning-rate multiplier')
plt.title('Adaptive step-size comparison')
plt.legend(ncol=2)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out / '03_step_scaling.png', dpi=200)
plt.close()
