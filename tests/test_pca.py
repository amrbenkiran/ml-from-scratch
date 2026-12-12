"""Tests for PCA, compared with scikit-learn."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA as SkPCA

from mlscratch import PCA
from mlscratch.base import NotFittedError


@pytest.fixture
def iris():
    return load_iris().data


def test_explained_variance_matches_sklearn(iris):
    ours = PCA(n_components=2).fit(iris)
    ref = SkPCA(n_components=2).fit(iris)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_, rtol=1e-6)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-6
    )


def test_components_match_sklearn_up_to_sign(iris):
    ours = PCA(n_components=3).fit(iris)
    ref = SkPCA(n_components=3).fit(iris)
    for a, b in zip(ours.components_, ref.components_):
        # v and -v are the same direction, so accept either
        assert np.allclose(a, b, atol=1e-6) or np.allclose(a, -b, atol=1e-6)


def test_components_are_orthonormal(iris):
    c = PCA().fit(iris).components_
    np.testing.assert_allclose(c @ c.T, np.eye(c.shape[0]), atol=1e-10)


def test_full_pca_reconstructs_data(iris):
    model = PCA().fit(iris)
    np.testing.assert_allclose(model.inverse_transform(model.transform(iris)), iris, atol=1e-10)


def test_variance_ratios_sum_to_one_with_all_components(iris):
    assert PCA().fit(iris).explained_variance_ratio_.sum() == pytest.approx(1.0)


def test_transform_shape(iris):
    assert PCA(n_components=2).fit_transform(iris).shape == (150, 2)


def test_bad_n_components_raises(iris):
    with pytest.raises(ValueError):
        PCA(n_components=10).fit(iris)


def test_transform_before_fit_raises():
    with pytest.raises(NotFittedError):
        PCA().transform([[1.0, 2.0]])