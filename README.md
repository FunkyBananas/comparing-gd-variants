# comparing-gd-variants



## Adaptive Stepsize Experiment

This experiment compares seven optimization methods: Gradient Descent, Stochastic Gradient Descent (SGD), Mini-batch SGD, Line Search, AdaGrad, RMSProp, and Adam, using logistic regression on the Wisconsin Breast Cancer dataset. The methods are evaluated based on convergence speed, computational cost, final objective gap, and step-size adaptation. SGD samples one example per update. Mini-batch SGD samples 32 distinct examples per update. Both use a fixed random seed. Work is measured in full-dataset evaluation equivalents, including the full training loss recorded after each update. In the original five-method comparison, the results show that Line Search achieves the fastest convergence, while ordinary Gradient Descent remains competitive. Overall, adaptive methods do not necessarily outperform classical methods, as optimizer performance depends on the structure of the optimization problem.

**Run the experiment:**

`python3 adaptive_stepsize.py`

**Generate comparison graphs:**

`python3 adaptive_stepsize_plot.py`