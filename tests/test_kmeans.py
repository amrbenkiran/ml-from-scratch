"""Tests for KMeans, compared with scikit-learn."""

import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from mlscratch import KMeans
from mlscratch.base import NotFittedError


@pytest.fixture
def blobs():
    X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=42)
    return X, y


def test_clusters_match_sklearn(blobs):
    X, _ = blobs
    ours = KMeans(n_clusters=4, random_state=0).fit(X)
    ref = SkKMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    # label numbers can differ, so compare the groupings with the adjusted Rand index
    assert adjusted_rand_score(ours.labels_, ref.labels_) > 0.99
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-3)


def test_finds_true_clusters(blobs):
    X, y = blobs
    labels = KMeans(n_clusters=4, random_state=0).fit_predict(X)
    assert adjusted_rand_score(labels, y) > 0.99


def test_same_random_state_gives_same_result(blobs):
    X, _ = blobs
    a = KMeans(n_clusters=4, random_state=7).fit(X)
    b = KMeans(n_clusters=4, random_state=7).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_allclose(a.cluster_centers_, b.cluster_centers_)


def test_predict_uses_nearest_centre(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    for k, centre in enumerate(model.cluster_centers_):
        assert model.predict(centre.reshape(1, -1))[0] == k


def test_inertia_is_sum_of_squared_distances(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    expected = np.sum((X - model.cluster_centers_[model.labels_]) ** 2)
    assert model.inertia_ == pytest.approx(expected)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        KMeans().predict([[1.0, 2.0]])