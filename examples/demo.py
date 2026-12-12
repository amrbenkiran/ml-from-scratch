"""Run every model, compare it with scikit-learn, and save the plots to assets/.

Usage:  python examples/demo.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files without opening windows
import matplotlib.pyplot as plt
import numpy as np
from sklearn import cluster, decomposition, linear_model
from sklearn.datasets import load_breast_cancer, load_iris, make_blobs, make_regression
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from mlscratch import PCA, KMeans, LinearRegression, LogisticRegression

ASSETS = Path(__file__).resolve().parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)


def linear_regression_demo():
    X, y = make_regression(n_samples=200, n_features=3, noise=10.0, random_state=0)
    ref = linear_model.LinearRegression().fit(X, y)
    normal = LinearRegression(method="normal").fit(X, y)
    gap = np.max(np.abs(normal.coef_ - ref.coef_))
    print(f"Linear regression (normal eq.): max coef gap vs sklearn = {gap:.1e}")

    fig, ax = plt.subplots(figsize=(7, 4))
    for lr in (0.005, 0.05, 0.5):
        model = LinearRegression(method="gd", learning_rate=lr, n_iters=300).fit(X, y)
        ax.plot(model.loss_history_, label=f"learning rate = {lr}")
    ax.set_yscale("log")
    ax.set_xlabel("Gradient descent step")
    ax.set_ylabel("MSE (log scale)")
    ax.set_title("Linear regression: effect of the learning rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "linear_loss_curves.png", dpi=150)
    plt.close(fig)


def logistic_regression_demo():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    ours = LogisticRegression(learning_rate=0.1, n_iters=3000).fit(X, y)
    ref = linear_model.LogisticRegression(max_iter=5000).fit(X, y)
    print(f"Logistic regression: accuracy {ours.score(X, y):.3f} (sklearn {ref.score(X, y):.3f})")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ours.loss_history_)
    ax.set_xlabel("Gradient descent step")
    ax.set_ylabel("Log-loss")
    ax.set_title("Logistic regression on the breast cancer dataset")
    fig.tight_layout()
    fig.savefig(ASSETS / "logistic_loss_curve.png", dpi=150)
    plt.close(fig)


def kmeans_demo():
    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=42)
    ours = KMeans(n_clusters=4, random_state=0).fit(X)
    ref = cluster.KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    ari = adjusted_rand_score(ours.labels_, ref.labels_)
    print(f"K-means: agreement with sklearn (adjusted Rand index) = {ari:.3f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X[:, 0], X[:, 1], c=ours.labels_, s=15, cmap="tab10")
    ax.scatter(*ours.cluster_centers_.T, c="black", marker="x", s=120, label="centroids")
    ax.set_title("K-means (from scratch) on synthetic blobs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "kmeans_clusters.png", dpi=150)
    plt.close(fig)


def pca_demo():
    iris = load_iris()
    ours = PCA(n_components=2).fit(iris.data)
    ref = decomposition.PCA(n_components=2).fit(iris.data)
    print(
        f"PCA: explained variance ratio {np.round(ours.explained_variance_ratio_, 4)} "
        f"(sklearn {np.round(ref.explained_variance_ratio_, 4)})"
    )

    Z = ours.transform(iris.data)
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, name in enumerate(iris.target_names):
        ax.scatter(*Z[iris.target == label].T, s=15, label=name)
    ratio = ours.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ratio[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.0%} of variance)")
    ax.set_title("Iris projected on 2 principal components")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "pca_iris.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    linear_regression_demo()
    logistic_regression_demo()
    kmeans_demo()
    pca_demo()
    print(f"Plots saved to {ASSETS}")