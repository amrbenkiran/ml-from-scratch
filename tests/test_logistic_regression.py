"""Tests for LogisticRegression. One is written for you; you write the rest.

Use tests/test_linear_regression.py as your model. Delete the skip markers as
you go. A test you wrote yourself is worth far more in an interview than one
you were given.
"""

import numpy as np
import pytest

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler


@pytest.fixture
def data():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)  # GD needs scaled features. Why? Answer in MATHS.md.
    return X, y


def test_sigmoid_is_stable_for_large_inputs():
    from mlscratch.logistic_regression import sigmoid

    z = np.array([-1000.0, 0.0, 1000.0])
    with np.errstate(over="raise", invalid="raise"):  # overflow becomes an error
        out = sigmoid(z)
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0], atol=1e-12)


@pytest.mark.skip(reason="TODO: write me")
def test_accuracy_close_to_sklearn(data):
    # Hint: sklearn.linear_model.LogisticRegression(penalty=None, max_iter=5000)
    # Matching coefficients exactly is hard for this model. Compare accuracy
    # (within 0.02) and the share of predictions that agree (above 0.97).
    ...


@pytest.mark.skip(reason="TODO: write me")
def test_log_loss_goes_down(data):
    ...


@pytest.mark.skip(reason="TODO: write me")
def test_predict_proba_is_between_0_and_1(data):
    ...
