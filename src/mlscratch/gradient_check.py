"""Numerical gradient checking.

The derivative is a slope, so it can be estimated without calculus:
    df/dx_i  is about  (f(x + eps * e_i) - f(x - eps * e_i)) / (2 * eps)
If a hand-derived (analytic) gradient matches this estimate, it is right.
"""

import numpy as np


def numerical_gradient(f, x, eps=1e-6):
    """Estimate the gradient of the scalar function f at the point x (a 1-D array)."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += eps
        x_minus[i] -= eps
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
    return grad