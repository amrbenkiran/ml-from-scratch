"""Linear regression, two ways: the normal equation and gradient descent.

Model:      y_hat = X @ w + b
Loss (MSE): L(w, b) = (1 / n) * sum((y_hat - y) ** 2)

Read docs/maths/01-linear-regression.md first, and fill it in as you go.
Rule for this repo: no scikit-learn inside src/. NumPy only.
"""

import numpy as np

from .base import NotFittedError, check_X, check_X_y


class LinearRegression:
    """Ordinary least squares linear regression.

    Parameters
    ----------
    method : "normal" or "gd"
        "normal" solves the normal equation in one step.
        "gd" uses batch gradient descent.
    learning_rate : float
        Step size for gradient descent. Ignored when method="normal".
    n_iters : int
        Number of gradient descent steps. Ignored when method="normal".

    Attributes (set by fit, sklearn-style names ending in "_")
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    loss_history_ : list of float, the MSE after each GD step (empty for "normal")
    """

    def __init__(self, method="normal", learning_rate=0.01, n_iters=1000):
        if method not in ("normal", "gd"):
            raise ValueError("method must be 'normal' or 'gd'")
        self.method = method
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.coef_ = None
        self.intercept_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if self.method == "normal":
            self._fit_normal_equation(X, y)
        else:
            self._fit_gradient_descent(X, y)
        return self  # returning self lets you write model.fit(X, y).predict(X)

    def _fit_normal_equation(self, X, y):
        # TODO 1: add a column of ones to X so the intercept becomes one more weight.
        #         Hint: np.hstack or np.c_. Call the result Xb, shape (n, d + 1).
        # TODO 2: solve (Xb.T @ Xb) theta = Xb.T @ y for theta.
        #         Use np.linalg.solve, not np.linalg.inv. In MATHS.md, write one
        #         sentence on why solve is better than inverting the matrix.
        # TODO 3: split theta into self.intercept_ (a float) and self.coef_ (an array).
        raise NotImplementedError("Implement the normal equation")

    def _fit_gradient_descent(self, X, y):
        n, d = X.shape
        w = np.zeros(d)
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.n_iters):
            # TODO 4: compute predictions y_hat = X @ w + b
            # TODO 5: compute the gradients of the MSE.
            #         Derive them on paper first and put the derivation in MATHS.md:
            #         dL/dw = (2 / n) * X.T @ (y_hat - y)
            #         dL/db = (2 / n) * sum(y_hat - y)
            # TODO 6: update w and b by stepping AGAINST the gradient.
            # TODO 7: append the current MSE to self.loss_history_
            raise NotImplementedError("Implement gradient descent")
        self.coef_ = w
        self.intercept_ = float(b)

    def predict(self, X):
        if self.coef_ is None:
            raise NotFittedError("Call fit() before predict()")
        X = check_X(X)
        # TODO 8: return X @ coef_ + intercept_
        raise NotImplementedError

    def score(self, X, y):
        """R^2 score, the same metric sklearn's .score() returns for regressors."""
        X, y = check_X_y(X, y)
        # TODO 9: R^2 = 1 - SS_res / SS_tot
        #         SS_res = sum((y - y_hat) ** 2), SS_tot = sum((y - mean(y)) ** 2)
        raise NotImplementedError
