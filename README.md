# ML from scratch

> README template. Fill it in at the end of the project; keep the structure.

Classic machine-learning algorithms written from scratch in NumPy, each one
tested against scikit-learn.

<!-- Add a loss-curve GIF or image here: ![loss curve](assets/loss_curve.gif) -->

## Results

| Algorithm | Trained with | Checked against sklearn | Maths notes |
|---|---|---|---|
| Linear regression | Normal equation, gradient descent | coefficients within 1e-6 / 1e-3 | [notes](docs/maths/01-linear-regression.md) |
| Logistic regression | Gradient descent | *fill in* | *link* |
| K-means | Lloyd's algorithm | *fill in* | *link* |
| PCA | Eigen-decomposition | *fill in* | *link* |

## Run it

```bash
git clone https://github.com/<your-username>/ml-from-scratch.git
cd ml-from-scratch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest -v
```

## What I learned

*Three bullet points, in your own words.*

## Licence

MIT
