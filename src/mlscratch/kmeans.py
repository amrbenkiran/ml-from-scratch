"""K-means clustering (Lloyd's algorithm).

No gradient here: it alternates two steps until nothing changes.
  1. Assign: each point goes to its nearest centroid.
  2. Update: each centroid moves to the mean of its points.

Design it yourself. Aim for sklearn's interface:
  KMeans(n_clusters=3, max_iter=300, tol=1e-4, random_state=None)
  .fit(X) sets cluster_centers_, labels_, inertia_ and n_iter_
  .predict(X) returns the nearest-centroid label for new points

Things to think about (and mention in MATHS.md):
  - How do you compute all point-to-centroid distances without a Python loop?
    Hint: broadcasting, X[:, None, :] - centers[None, :, :]
  - What happens if a cluster ends up empty?
  - Why does the result depend on the starting centroids? (Look up k-means++.)
"""

import numpy as np

from .base import NotFittedError, check_X


class KMeans:
    pass  # TODO
