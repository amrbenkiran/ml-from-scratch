"""Tests for LinearRegression. These are given to you complete, as a model of
what a good test looks like. You will write the tests for the other models."""

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression as SkLinearRegression

from mlscratch import LinearRegression
from mlscratch.base import NotFittedError


@pytest.fixture
def data():
    X, y = make_regression(n_samples=200, n_features=3, noise=10.0, random_state=0)
    return X, y


def test_normal_equation_matches_sklearn(data):
    X, y = data
    ours = LinearRegression(method="normal").fit(X, y)
    ref = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-6)
    assert ours.intercept_ == pytest.approx(ref.intercept_, abs=1e-6)


def test_gradient_descent_matches_sklearn(data):
    X, y = data
    ours = LinearRegression(method="gd", learning_rate=0.05, n_iters=2000).fit(X, y)
    ref = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-3)
    assert ours.intercept_ == pytest.approx(ref.intercept_, abs=1e-3)


def test_loss_goes_down(data):
    X, y = data
    model = LinearRegression(method="gd", learning_rate=0.05, n_iters=200).fit(X, y)
    assert len(model.loss_history_) == 200
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_predict_and_score_match_sklearn(data):
    X, y = data
    ours = LinearRegression().fit(X, y)
    ref = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-6)
    assert ours.score(X, y) == pytest.approx(ref.score(X, y), abs=1e-9)


def test_recovers_a_known_line():
    # y = 3x + 2 with no noise: the model must find exactly 3 and 2.
    X = np.arange(10, dtype=float).reshape(-1, 1)
    y = 3 * X.ravel() + 2
    model = LinearRegression().fit(X, y)
    assert model.coef_[0] == pytest.approx(3.0)
    assert model.intercept_ == pytest.approx(2.0)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        LinearRegression().predict([[1.0]])
