"""Real-data benchmark: centered, unscaled diabetes features; standardized target.
Run: python3 diabetes_experiment.py
Reuses all nine optimizers and the tuning protocol from the group repository.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from threadpoolctl import threadpool_limits
from adaptive_stepsize import METHODS, make_objective, tune_rate, summarize

OUT = Path(__file__).resolve().parent
STEPS = 500
LAM = 0.01

def main():
    data = load_diabetes(scaled=False, as_frame=True)
    data.frame.to_csv(OUT / 'diabetes.csv', index=False)
    X = data.data.to_numpy()
    y = data.target.to_numpy()
    # Center features without equalizing their scales; standardize target.
    X = X - X.mean(axis=0)
    y = (y - y.mean()) / y.std()
    X = np.column_stack([np.ones(len(X)), X])
    n, d = X.shape
    loss, gradient = make_objective(X, y, 'regression', LAM)
    H = X.T @ X / n + np.diag([0] + [LAM] * (d-1))
    w_star = np.linalg.solve(H, X.T @ y / n)
    f_star = loss(w_star)
    histories, rows, tuning_rows = [], [], []
    with threadpool_limits(limits=1):
        for method in METHODS:
            lr, history, tuning = tune_rate(method, loss, gradient, d, STEPS, f_star, n)
            rows.append(summarize(method, lr, history, f_star))
            histories.append(history.assign(method=method, base_rate=lr,
                                            objective_gap=history['loss']-f_star))
            tuning_rows.extend(tuning)
    summary = pd.DataFrame(rows)
    history = pd.concat(histories, ignore_index=True)
    summary.to_csv(OUT / 'diabetes_summary.csv', index=False)
    history.to_csv(OUT / 'diabetes_history.csv', index=False)
    pd.DataFrame(tuning_rows).to_csv(OUT / 'diabetes_rate_sweep.csv', index=False)
    for column, label, filename in [
        ('iteration', 'Iteration', 'diabetes_convergence_iteration.png'),
        ('work', 'Full-dataset-equivalent evaluations', 'diabetes_convergence_work.png')]:
        plt.figure(figsize=(10, 5.6))
        for method in METHODS:
            h = history[history['method'] == method]
            plt.semilogy(h[column], h['objective_gap'].clip(lower=1e-12), label=method, linewidth=2)
        plt.axhline(1e-4, linestyle='--', linewidth=1, label='Target gap')
        plt.xlabel(label)
        plt.ylabel('Objective gap')
        plt.title('Diabetes dataset: ridge regression with unequal feature scales')
        plt.legend(ncol=2, fontsize=9)
        plt.grid(alpha=.25)
        plt.tight_layout()
        plt.savefig(OUT / filename, dpi=200)
        plt.close()
    print('Feature standard deviations:', data.data.std(ddof=0).to_dict())
    print('Hessian condition number:', np.linalg.cond(H))
    print('Reference objective:', f_star)
    print('Reference gradient norm:', np.linalg.norm(gradient(w_star)))
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()
