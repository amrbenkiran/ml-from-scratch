"""Logistic regression for binary classification, trained with gradient descent.

Model:  p = sigmoid(X @ w + b), where sigmoid(z) = 1 / (1 + exp(-z))
Loss:   binary cross-entropy (log-loss)
Gradient: dL/dw = (1 / n) * X.T @ (p - y),  dL/db = (1 / n) * sum(p - y)
"""

import numpy as np

from .base import NotFittedError, check_X, check_X_y

_EPS = 1e-12  # keeps log() away from log(0)


def sigmoid(z):
    """Numerically stable sigmoid: clipping z keeps exp() from overflowing."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def log_loss(y, p):
    p = np.clip(p, _EPS, 1 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class LogisticRegression:
    """Binary logistic regression trained with batch gradient descent. Labels must be 0 and 1."""

    def __init__(self, learning_rate=0.1, n_iters=1000, threshold=0.5):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.threshold = threshold
        self.coef_ = None
        self.intercept_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y must contain only 0 and 1")
        n, d = X.shape
        w = np.zeros(d)
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.n_iters):
            p = sigmoid(X @ w + b)
            error = p - y
            w -= self.learning_rate * (X.T @ error) / n
            b -= self.learning_rate * error.sum() / n
            self.loss_history_.append(log_loss(y, sigmoid(X @ w + b)))
        self.coef_ = w
        self.intercept_ = float(b)
        return self

    def predict_proba(self, X):
        """Return the probability of class 1 for each row."""
        if self.coef_ is None:
            raise NotFittedError("Call fit() before predict_proba()")
        X = check_X(X)
        return sigmoid(X @ self.coef_ + self.intercept_)

    def predict(self, X):
        """Return 0 or 1 for each row, using self.threshold."""
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def score(self, X, y):
        """Accuracy, like sklearn's classifier .score()."""
        X, y = check_X_y(X, y)
        return float(np.mean(self.predict(X) == y))