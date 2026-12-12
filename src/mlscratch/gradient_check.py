"""Numerical gradient checking.

Idea: the derivative is a slope, so you can estimate it without calculus:
    df/dx_i  is about  (f(x + eps * e_i) - f(x - eps * e_i)) / (2 * eps)
If your hand-derived (analytic) gradient matches this estimate, it is right.
"""

import numpy as np


def numerical_gradient(f, x, eps=1e-6):
    """Estimate the gradient of the scalar function f at the point x (a 1-D array).

    Returns an array with the same shape as x.
    """
    # TODO: loop over each index i, nudge x[i] up and down by eps,
    #       and apply the central difference formula above.
    #       Copy x before changing it, so you do not modify the caller's array.
    raise NotImplementedError
