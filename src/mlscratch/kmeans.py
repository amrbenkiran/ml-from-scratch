"""K-means clustering (Lloyd's algorithm) with k-means++ initialisation."""

import numpy as np

from .base import NotFittedError, check_X


def _squared_distances(X, centers):
    """Squared distance from every point to every centre, shape (n_samples, k)."""
    diff = X[:, None, :] - centers[None, :, :]
    return np.sum(diff ** 2, axis=2)


class KMeans:
    """K-means clustering with sklearn-style attributes:
    cluster_centers_, labels_, inertia_, n_iter_."""

    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, n_init=10, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None

    def _init_centers(self, X, rng):
        """k-means++: pick starting centres that are spread out."""
        n = X.shape[0]
        centers = [X[rng.integers(n)]]
        for _ in range(1, self.n_clusters):
            d2 = _squared_distances(X, np.array(centers)).min(axis=1)
            probs = d2 / d2.sum()
            centers.append(X[rng.choice(n, p=probs)])
        return np.array(centers)

    def _single_run(self, X, rng):
        centers = self._init_centers(X, rng)
        for i in range(1, self.max_iter + 1):
            labels = _squared_distances(X, centers).argmin(axis=1)
            new_centers = centers.copy()
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:  # an empty cluster keeps its old centre
                    new_centers[k] = members.mean(axis=0)
            shift = np.max(np.linalg.norm(new_centers - centers, axis=1))
            centers = new_centers
            if shift <= self.tol:
                break
        labels = _squared_distances(X, centers).argmin(axis=1)
        inertia = float(_squared_distances(X, centers).min(axis=1).sum())
        return centers, labels, inertia, i

    def fit(self, X):
        X = check_X(X)
        if self.n_clusters > X.shape[0]:
            raise ValueError("n_clusters cannot be larger than the number of samples")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            run = self._single_run(X, rng)
            if best is None or run[2] < best[2]:
                best = run
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X):
        if self.cluster_centers_ is None:
            raise NotFittedError("Call fit() before predict()")
        X = check_X(X)
        return _squared_distances(X, self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_