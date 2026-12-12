"""Small helpers shared by every model. This file is given to you complete."""

import numpy as np


def check_X(X):
    """Turn X into a 2-D float array of shape (n_samples, n_features)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    return X


def check_X_y(X, y):
    """Check that X and y have matching lengths and return them as float arrays."""
    X = check_X(X)
    y = np.asarray(y, dtype=float).ravel()
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
    return X, y


class NotFittedError(RuntimeError):
    """Raised when predict() is called before fit()."""
