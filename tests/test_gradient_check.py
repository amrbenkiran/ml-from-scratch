"""Gradient checking: is the gradient you derived by hand correct?"""

import numpy as np
from sklearn.datasets import make_regression

from mlscratch.gradient_check import numerical_gradient


def test_numerical_gradient_of_a_simple_function():
    # f(x) = x0^2 + 3*x1, so the true gradient is [2*x0, 3].
    f = lambda x: x[0] ** 2 + 3 * x[1]
    x = np.array([2.0, -1.0])
    np.testing.assert_allclose(numerical_gradient(f, x), [4.0, 3.0], atol=1e-5)


def test_mse_gradient_formula_is_correct():
    # This test checks the formula in your MATHS.md, not just your code.
    X, y = make_regression(n_samples=50, n_features=4, noise=5.0, random_state=1)
    w = np.random.default_rng(0).normal(size=4)

    def mse(w):
        return np.mean((X @ w - y) ** 2)

    analytic = (2 / len(y)) * X.T @ (X @ w - y)
    numeric = numerical_gradient(mse, w)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4)

# TODO (when you do logistic regression): add the same check for the log-loss gradient.
