# ML from scratch

Four classic machine-learning algorithms implemented from scratch in NumPy, each one tested against scikit-learn.

![Effect of the learning rate on gradient descent](assets/linear_loss_curves.png)

## Results

| Algorithm | How it is trained | Result vs scikit-learn |
|---|---|---|
| Linear regression | Normal equation and gradient descent | Coefficients match to 1e-13 |
| Logistic regression | Gradient descent on log-loss | Same accuracy (98.8%) on the breast cancer dataset |
| K-means | Lloyd's algorithm with k-means++ initialisation | Identical clusters (adjusted Rand index 1.0) |
| PCA | Eigen-decomposition of the covariance matrix | Same explained variance (92.5% + 5.3% on Iris) |

29 automated tests (pytest) compare every model with scikit-learn and run on each push with GitHub Actions. A numerical gradient check confirms the hand-derived gradients.

| K-means | PCA on Iris |
|---|---|
| ![K-means clusters](assets/kmeans_clusters.png) | ![PCA projection](assets/pca_iris.png) |

## What is inside

- `src/mlscratch/`: the four models, with the same `fit` / `predict` interface as scikit-learn (NumPy only)
- `tests/`: comparisons with scikit-learn, edge cases and gradient checks
- `examples/demo.py`: runs every model and draws the plots above

## Run it

```bash
git clone https://github.com/amrbenkiran/ml-from-scratch.git
cd ml-from-scratch
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
python examples/demo.py
```

## What I learned

- Gradient descent is the same loop for linear and logistic regression: only the activation and the loss change, and the gradient keeps the form Xᵀ(prediction − y).
- Numerical stability matters: a naive sigmoid overflows for large inputs, and solving a linear system is more accurate than inverting a matrix.
- PCA is the linear algebra of eigenvectors applied to the covariance matrix, and testing it needs care because v and −v are both valid answers.

## How I built it

I built this project with the help of an AI tutor, which explained each algorithm step by step. I can explain every line of the code.

## Licence

MIT
