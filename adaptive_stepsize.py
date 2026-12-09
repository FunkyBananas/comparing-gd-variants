"""Compare gradient-based optimizers on the same training objective."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Experiment settings: all methods use the same candidate learning rates.
METHODS = ['GD', 'SGD', 'SGD (decay)', 'Mini-batch SGD', 'Mini-batch SGD (decay)',
           'Line search', 'Momentum', 'Nesterov', 'AdaGrad', 'RMSProp', 'Adam']
STOCHASTIC_BATCH_SIZES = {
    'SGD': 1, 'SGD (decay)': 1,
    'Mini-batch SGD': 32, 'Mini-batch SGD (decay)': 32,
}
DECAYING_SGD_METHODS = {'SGD (decay)', 'Mini-batch SGD (decay)'}
RATES = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03,
         0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
MOMENTUM = 0.9
EPSILON = 1e-8
GRAD_TOL = 1e-7
GAP_TOL = 1e-4
GAP_FLOOR = 1e-12
SGD_SEED = 0


# LOAD DATA 

def load_data(csv, target, task):
    if csv is None:
        data = load_diabetes(scaled=False)
        X = data.data / data.data.std()
        y = (data.target - data.target.mean())  / data.target.std()
        task = 'regression'
        name = 'Diabetes (demo)'
    else:
        data = pd.read_csv(csv, float_precision='round_trip')
        if target not in data.columns:
            raise ValueError('Use --target to specify the label column.')
        if data.isna().any().any():
            raise ValueError('Please handle missing values first.')

        # Separate features and labels. Encode categorical features as numbers.
        y = data.pop(target).to_numpy()
        features = pd.get_dummies(data, drop_first=True, dtype=float)
        X = features.to_numpy(dtype=float)

        if task == 'auto':
            if len(np.unique(y)) == 2:
                task = 'binary'
            else:
                task = 'regression'

        if task == 'binary':
            labels, y = np.unique(y, return_inverse=True)
            if len(labels) != 2:
                raise ValueError('Binary classification needs two labels.')
            print('Target encoding:', dict(zip(labels.tolist(), [0, 1])))

        y = np.asarray(y, dtype=float)
        name = Path(csv).stem
        if name == 'wisconsin_breast_cancer':
            name = 'Wisconsin Breast Cancer (demo)'

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Input must contain finite values.')

    # Standardize features, then add a column for the intercept w[0].
    X = np.ascontiguousarray(X)
    #X = StandardScaler().fit_transform(X)
    X = np.column_stack([np.ones(len(X)), X])
    return X, y, task, name


# OBJECTIVE AND GRADIENT

def make_objective(X, y, task, lam):
    """Return two functions: loss(w) and gradient(w)."""
    def loss(w):
        predictions = X @ w
        if task == 'binary':
            # Stable version of log(1 + exp(z)) - y*z.
            data_loss = np.mean(np.logaddexp(0, predictions) - y * predictions)
        else:
            data_loss = 0.5 * np.mean((predictions - y) ** 2)

        # L2 regularization; do not penalize the intercept.
        penalty = 0.5 * lam * np.dot(w[1:], w[1:])
        return float(data_loss + penalty)

    def gradient(w, rows=None):
        batch_X = X if rows is None else X[rows]
        batch_y = y if rows is None else y[rows]
        predictions = batch_X @ w
        if task == 'binary':
            residual = expit(predictions) - batch_y
        else:
            residual = predictions - batch_y

        g = batch_X.T @ residual / len(batch_X)
        g[1:] += lam * w[1:]
        return g

    return loss, gradient


# OPTIMIZER UPDATES
# Each function performs ONE update, not an entire optimization run.
# scale is a vector of learning-rate multipliers, one per parameter.

def gradient_descent(w, g, lr):
    """Fixed step size: the ordinary hiker."""
    scale = np.full(len(w), lr)
    new_w = w - scale * g
    return new_w, scale


def stochastic_gradient_descent(w, lr, gradient, rng, n_samples, batch_size):
    """Take a fixed-size step using the gradient of sampled examples."""
    rows = rng.choice(n_samples, size=batch_size, replace=False)
    return gradient_descent(w, gradient(w, rows), lr)


def decaying_stochastic_gradient_descent(w, lr, gradient, rng, n_samples,
                                         batch_size, completed_updates):
    """Use inverse decay with one plus the number of completed data passes."""
    passes = completed_updates * batch_size / n_samples
    rate = lr / (1 + passes)
    return stochastic_gradient_descent(w, rate, gradient, rng, n_samples, batch_size)


def line_search(w, g, lr, loss, current_loss):
    """Try a step, check the loss, and halve the step if needed."""
    alpha = lr
    gradient_norm_squared = np.dot(g, g)
    evaluations = 0

    for attempt in range(80):
        new_w = w - alpha * g
        new_loss = loss(new_w)
        evaluations += 1

        # Armijo condition: require sufficient decrease in the objective.
        required_loss = current_loss - 1e-4 * alpha * gradient_norm_squared
        if np.isfinite(new_loss) and new_loss <= required_loss:
            scale = np.full(len(w), alpha)
            return new_w, scale, new_loss, evaluations

        alpha = alpha * 0.5

    # No acceptable step found: keep the old point.
    return w.copy(), np.zeros(len(w)), current_loss, evaluations

def momentum(w, g, lr, v):
           v = MOMENTUM * v - lr * g
           scale = np.full(len(w), lr)
           new_w = w + v
           return new_w, scale, v

def nesterov(w, g_lookahead, lr, v):
           v = MOMENTUM * v -lr * g_lookahead
           scale = np.full(len(w), lr)
           new_w = w + v
           return new_w, scale, v

def nesterov_lookahead(w, v): 
           """Point to where gradient is being evaluated"""
           return w + MOMENTUM * v
           
def adagrad(w, g, lr, v):
    """Remember every past squared gradient: the hiker with a notebook."""
    v = v + g * g
    scale = lr / (np.sqrt(v) + EPSILON)
    new_w = w - scale * g
    return new_w, scale, v


def rmsprop(w, g, lr, v):
    """Give more weight to recent squared gradients."""
    decay = 0.9
    v = decay * v + (1 - decay) * g * g
    scale = lr / (np.sqrt(v) + EPSILON)
    new_w = w - scale * g
    return new_w, scale, v


def adam(w, g, lr, m, v, t):
    """Combine a smoothed direction (momentum) and adaptive scaling."""
    beta1 = 0.9
    beta2 = 0.999

    # First moment: average signed gradients.
    m = beta1 * m + (1 - beta1) * g
    # Second moment: average squared gradients.
    v = beta2 * v + (1 - beta2) * g * g

    # Correct the bias caused by initializing m and v at zero.
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)

    scale = lr / (np.sqrt(v_hat) + EPSILON)
    new_w = w - scale * m_hat
    return new_w, scale, m, v


# RUN ONE OPTIMIZER AND RECORD ITS PROGRESS 

def optimize(method, lr, loss, gradient, d, steps, n_samples):
    # Every run starts from the same point and with empty gradient history.
    w = np.zeros(d)
    m = np.zeros(d)
    v = np.zeros(d)
    current_loss = loss(w)
    n_f = 1  # number of loss evaluations
    n_g = 0  # number of gradient evaluations
    batch_size = min(STOCHASTIC_BATCH_SIZES.get(method, n_samples), n_samples)
    stochastic = method in STOCHASTIC_BATCH_SIZES
    rng = np.random.default_rng(SGD_SEED) if stochastic else None

    # Record the starting point (iteration zero).
    history = []
    history.append({'loss': current_loss, 'n_f': n_f, 'n_g': n_g,
                    'scale_median': np.nan, 'scale_min': np.nan,
                    'scale_max': np.nan})

    for t in range(1, steps + 1):
        n_g += 1

        if not stochastic:
                   if method == 'Nesterov':
                              g = gradient(nesterov_lookahead(w,v))
                   else:
                       g = gradient(w)
                       if np.linalg.norm(g) <= GRAD_TOL:
                           history[-1]['n_g'] = n_g
                           break

        if method in DECAYING_SGD_METHODS:
            w, scale = decaying_stochastic_gradient_descent(
                w, lr, gradient, rng, n_samples, batch_size, t - 1)
        elif stochastic:
            w, scale = stochastic_gradient_descent(
                w, lr, gradient, rng, n_samples, batch_size)
        elif method == 'GD':
            w, scale = gradient_descent(w, g, lr)
        elif method == 'Line search':
            w, scale, current_loss, evaluations = line_search(
                w, g, lr, loss, current_loss)
            n_f += evaluations
        elif method == 'Momentum':
            w, scale, v = momentum(w, g, lr, v)
        elif method == 'Nesterov':
            w, scale, v = nesterov(w, g, lr, v)
        elif method == 'AdaGrad':
            w, scale, v = adagrad(w, g, lr, v)
        elif method == 'RMSProp':
            w, scale, v = rmsprop(w, g, lr, v)
        elif method == 'Adam':
            w, scale, m, v = adam(w, g, lr, m, v, t)
        else:
            raise ValueError('Unknown method: ' + method)

        # Line search has already evaluated the accepted point.
        if method != 'Line search':
            current_loss = loss(w)
            n_f += 1

        if not np.isfinite(current_loss):
            current_loss = np.inf

        history.append({'loss': current_loss, 'n_f': n_f, 'n_g': n_g,
                        'scale_median': np.median(scale),
                        'scale_min': np.min(scale),
                        'scale_max': np.max(scale)})

        if not np.isfinite(current_loss):
            break

    # Count each evaluation by the fraction of the dataset it processes.
    result = pd.DataFrame(history)

    result.loc[:, 'iteration'] = np.arange(len(result))
    gradient_fraction = batch_size / n_samples
    result.loc[:, 'work'] = result['n_f'] + gradient_fraction * result['n_g']

    return result


# CHOOSE A LEARNING RATE FOR EACH METHOD

def tune_rate(method, loss, gradient, d, steps, f_star, n_samples):
    best_score = np.inf
    best_rate = None
    best_history = None
    tuning = []

    for lr in RATES:
        # Large candidate rates can diverge. Suppress overflow warnings here.
        with np.errstate(over='ignore', invalid='ignore'):
            history = optimize(method, lr, loss, gradient, d, steps, n_samples)

        final_loss = history['loss'].iloc[-1]
        gaps = np.maximum(history['loss'].to_numpy() - f_star, GAP_FLOOR)

        # If a run stopped early, repeat its final gap for scoring only.
        # This gives every candidate the same scoring horizon.
        missing = steps + 1 - len(gaps)
        gaps = np.pad(gaps, (0, missing), mode='edge')

        score = np.inf
        if np.isfinite(final_loss):
            score = float(np.mean(np.log10(gaps)))

        tuning.append({'method': method, 'base_rate': lr,
                       'final_loss': final_loss, 'mean_log10_gap': score})

        # Keep the candidate with the smallest average log objective gap.
        if score < best_score:
            best_score = score
            best_rate = lr
            best_history = history

    if best_history is None:
        raise RuntimeError('All candidate rates failed for ' + method)
    return best_rate, best_history, tuning


def summarize(method, lr, history, f_star):
    final_loss = history['loss'].iloc[-1]
    hits = history[history['loss'] - f_star <= GAP_TOL]
    first_iteration = None
    first_work = None
    if len(hits) > 0:
        first_iteration = int(hits['iteration'].iloc[0])
        first_work = float(hits['work'].iloc[0])

    return {'method': method, 'base_rate': lr, 'final_loss': final_loss,
            'final_gap': max(final_loss - f_star, 0.0),
            'updates': len(history) - 1,
            'loss_evals': int(history['n_f'].iloc[-1]),
            'grad_evals': int(history['n_g'].iloc[-1]),
            'first_iter_gap_1e-4': first_iteration,
            'first_work_gap_1e-4': first_work}


# DRAW COMPARISON GRAPHS

def plot_gap(histories, f_star, name, out, x_column, x_label, filename):
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout='constrained')
    for method in METHODS:
        history = histories[method]
        gap = np.maximum(history['loss'].to_numpy() - f_star, GAP_FLOOR)
        ax.semilogy(history[x_column], gap, label=method, lw=2)

    ax.set_xlabel(x_label)
    ax.set_ylabel('Training objective gap')
    ax.set_title('Convergence: ' + name)
    ax.grid(alpha=0.22, which='both')
    ax.legend(ncol=2, fontsize=10)
    fig.savefig(out / filename, dpi=200)
    plt.close(fig)


def plot(histories, f_star, name, out):
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 160})

    plot_gap(histories, f_star, name, out, 'iteration', 'Iteration',
             '01_gap_vs_iteration.png')
    plot_gap(histories, f_star, name, out, 'work',
             'Cumulative loss + gradient evaluations', '02_gap_vs_work.png')

    # Plot the median coordinate multiplier, not the length of the update.
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout='constrained')
    for method in METHODS:
        if method in ('SGD', 'Mini-batch SGD'):
            continue
        history = histories[method].iloc[1:]
        scale = history['scale_median']
        scale = scale.where(scale > 0)
        ax.semilogy(history['iteration'], scale, label=method, lw=2)

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Median coordinate-wise multiplier')
    ax.set_title('How the step scaling adapts: ' + name)
    ax.grid(alpha=0.22, which='both')
    ax.legend(ncol=2, fontsize=10)
    fig.savefig(out / '03_step_scaling.png', dpi=200)
    plt.close(fig)


# MAIN EXPERIMENT 
def main():

    # Experimental settings
    steps = 500
    lam = 0.01

    # Load the Wisconsin Breast Cancer dataset
    X, y, task, name = load_data(None, None, 'binary')

    # Define the objective function and gradient
    loss, gradient = make_objective(X, y, task, lam)
    d = X.shape[1]

    # Store experimental results
    summary_rows = []
    history_rows = []

    with threadpool_limits(limits=1):

        # Compute the reference optimal objective value
        ref = minimize(
            loss,
            np.zeros(d),
            jac=gradient,
            method='L-BFGS-B',
            options={
                'gtol': 1e-12,
                'ftol': 1e-15,
                'maxiter': 10000
            }
        )

        f_star = ref.fun

        # Run each optimization method
        for method in METHODS:

            # Find the best learning rate
            lr, history, tuning = tune_rate(
                method, loss, gradient, d, steps, f_star, len(X)
            )

            # Collect performance statistics
            result = summarize(method, lr, history, f_star)
            summary_rows.append(result)

            # Store the iteration history of this optimizer
            history = history.assign(
                method=method,
                base_rate=lr,
                objective_gap=history['loss'] - f_star
            )

            history_rows.append(history)

    # Display the comparison table
    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))

    # Save the iteration histories to a CSV file
    # Combine and save all optimizer histories
    pd.concat(history_rows, ignore_index=True).to_csv(
        'adaptive_stepsize_history.csv', index=False
    )

    # Save the experimental results to a CSV file
    summary.to_csv('adaptive_stepsize_summary.csv', index=False)



if __name__ == '__main__':
    main()

