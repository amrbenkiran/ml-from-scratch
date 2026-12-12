"""Principal component analysis via eigen-decomposition of the covariance matrix."""

import numpy as np

from .base import NotFittedError, check_X


class PCA:
    """PCA with sklearn-style attributes: components_, explained_variance_,
    explained_variance_ratio_, mean_."""

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None

    def fit(self, X):
        X = check_X(X)
        n, d = X.shape
        k = d if self.n_components is None else self.n_components
        if not 1 <= k <= d:
            raise ValueError(f"n_components must be between 1 and {d}")

        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        cov = Xc.T @ Xc / (n - 1)

        # eigh returns eigenvalues smallest first; we want largest first.
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        # v and -v are both valid eigenvectors; fix the sign so results are reproducible.
        signs = np.sign(eigenvectors[np.abs(eigenvectors).argmax(axis=0), range(d)])
        eigenvectors = eigenvectors * signs

        self.components_ = eigenvectors[:, :k].T
        self.explained_variance_ = eigenvalues[:k]
        self.explained_variance_ratio_ = eigenvalues[:k] / eigenvalues.sum()
        return self

    def transform(self, X):
        if self.components_ is None:
            raise NotFittedError("Call fit() before transform()")
        X = check_X(X)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """Map projected points back to the original space (lossy if k < d)."""
        if self.components_ is None:
            raise NotFittedError("Call fit() before inverse_transform()")
        return np.asarray(Z, dtype=float) @ self.components_ + self.mean_