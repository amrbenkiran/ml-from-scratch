"""Principal component analysis.

Steps:
  1. Centre the data: subtract the mean of each column.
  2. Covariance matrix: C = Xc.T @ Xc / (n - 1)
  3. Eigen-decomposition of C (np.linalg.eigh, because C is symmetric).
  4. Sort eigenvectors by eigenvalue, largest first, and keep n_components.
  5. transform(X) = (X - mean_) @ components_.T

Aim for sklearn's attributes: components_, explained_variance_,
explained_variance_ratio_, mean_.

Testing trap: an eigenvector multiplied by -1 is still an eigenvector, so your
components may have the opposite sign to sklearn's. Your test must allow for it.
"""

import numpy as np

from .base import NotFittedError, check_X


class PCA:
    pass  # TODO
