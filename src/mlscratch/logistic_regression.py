"""Logistic regression for binary classification, trained with gradient descent.

Start this only after every linear regression test passes.

Model:  p = sigmoid(X @ w + b), where sigmoid(z) = 1 / (1 + exp(-z))
Loss:   binary cross-entropy (log-loss)
        L = -(1 / n) * sum(y * log(p) + (1 - y) * log(1 - p))

The surprise you should discover and write about in MATHS.md: the gradient
has exactly the same shape as linear regression's, dL/dw = (1 / n) * X.T @ (p - y).
"""

import numpy as np

from .base import NotFittedError, check_X, check_X_y


def sigmoid(z):
    # TODO: implement it. Then test it with z = 1000 and z = -1000.
    #       If you get a warning or nan, look up np.clip or a "numerically
    #       stable sigmoid", and explain the fix in MATHS.md.
    raise NotImplementedError


class LogisticRegression:
    def __init__(self, learning_rate=0.1, n_iters=1000, threshold=0.5):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.threshold = threshold
        self.coef_ = None
        self.intercept_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        # TODO: same loop structure as LinearRegression._fit_gradient_descent,
        #       with sigmoid on the predictions and log-loss in loss_history_.
        raise NotImplementedError

    def predict_proba(self, X):
        """Return the probability of class 1 for each row, shape (n_samples,)."""
        raise NotImplementedError

    def predict(self, X):
        """Return 0 or 1 for each row, using self.threshold."""
        raise NotImplementedError

    def score(self, X, y):
        """Accuracy, like sklearn's classifier .score()."""
        raise NotImplementedError
