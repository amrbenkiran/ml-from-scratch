"""Linear regression, two ways: the normal equation and gradient descent.

Model:      y_hat = X @ w + b
Loss (MSE): L(w, b) = (1 / n) * sum((y_hat - y) ** 2)
"""

import numpy as np

from .base import NotFittedError, check_X, check_X_y


class LinearRegression:
    """Ordinary least squares linear regression.

    method="normal" solves the normal equation in one step.
    method="gd" uses batch gradient descent.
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
        return self

    def _fit_normal_equation(self, X, y):
        # A column of ones turns the intercept b into one more weight.
        Xb = np.c_[np.ones(X.shape[0]), X]
        # Setting the gradient of the MSE to zero gives (Xb^T Xb) theta = Xb^T y.
        # solve() is faster and more accurate than computing the inverse.
        theta = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        self.loss_history_ = []

    def _fit_gradient_descent(self, X, y):
        n, d = X.shape
        w = np.zeros(d)
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.n_iters):
            y_hat = X @ w + b
            error = y_hat - y
            grad_w = (2 / n) * X.T @ error
            grad_b = (2 / n) * error.sum()
            w -= self.learning_rate * grad_w
            b -= self.learning_rate * grad_b
            self.loss_history_.append(float(np.mean((X @ w + b - y) ** 2)))
        self.coef_ = w
        self.intercept_ = float(b)

    def predict(self, X):
        if self.coef_ is None:
            raise NotFittedError("Call fit() before predict()")
        X = check_X(X)
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        """R^2 score, the same metric sklearn's .score() returns for regressors."""
        X, y = check_X_y(X, y)
        y_hat = self.predict(X)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1 - ss_res / ss_tot)