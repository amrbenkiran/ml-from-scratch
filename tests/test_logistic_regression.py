"""Tests for LogisticRegression, compared with scikit-learn."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.preprocessing import StandardScaler

from mlscratch.base import NotFittedError
from mlscratch.logistic_regression import LogisticRegression, sigmoid


@pytest.fixture
def data():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)  # gradient descent needs scaled features
    return X, y


def test_sigmoid_is_stable_for_large_inputs():
    z = np.array([-1000.0, 0.0, 1000.0])
    with np.errstate(over="raise", invalid="raise"):  # overflow becomes an error
        out = sigmoid(z)
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0], atol=1e-12)


def test_accuracy_close_to_sklearn(data):
    X, y = data
    ours = LogisticRegression(learning_rate=0.1, n_iters=3000).fit(X, y)
    ref = SkLogisticRegression(max_iter=5000).fit(X, y)
    assert ours.score(X, y) == pytest.approx(ref.score(X, y), abs=0.02)
    assert np.mean(ours.predict(X) == ref.predict(X)) > 0.97


def test_log_loss_goes_down(data):
    X, y = data
    history = LogisticRegression(n_iters=300).fit(X, y).loss_history_
    assert len(history) == 300
    assert history[-1] < history[0]


def test_predict_proba_is_between_0_and_1(data):
    X, y = data
    p = LogisticRegression(n_iters=200).fit(X, y).predict_proba(X)
    assert p.shape == (X.shape[0],)
    assert np.all((p >= 0) & (p <= 1))


def test_separable_toy_problem():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression(learning_rate=0.5, n_iters=500).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)


def test_rejects_non_binary_labels():
    with pytest.raises(ValueError):
        LogisticRegression().fit([[0.0], [1.0], [2.0]], [0, 1, 2])


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        LogisticRegression().predict([[1.0]])