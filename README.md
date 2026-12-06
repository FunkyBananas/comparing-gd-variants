# comparing-gd-variants



## Adaptive Stepsize Experiment

This experiment compares five optimization methods: Gradient Descent, Line Search, AdaGrad, RMSProp, and Adam, using logistic regression on the Wisconsin Breast Cancer dataset. The methods are evaluated based on convergence speed, computational cost, final objective gap, and step-size adaptation. The results show that Line Search achieves the fastest convergence, while ordinary Gradient Descent remains competitive. Overall, adaptive methods do not necessarily outperform classical methods, as optimizer performance depends on the structure of the optimization problem.

**Run the experiment:**

`python3 adaptive_stepsize.py`

**Generate comparison graphs:**

`python3 plot_results.py`