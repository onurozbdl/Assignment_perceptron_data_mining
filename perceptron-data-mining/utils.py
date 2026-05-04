from pathlib import Path
import numpy as np


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def generate_dataset(sigma2, n=100):
    """Generate a two-class synthetic dataset."""
    covariance = sigma2 * np.eye(2)

    X_class_1 = np.random.multivariate_normal([1, 0], covariance, n)
    X_class_0 = np.random.multivariate_normal([-1, 0], covariance, n)

    X = np.vstack([X_class_1, X_class_0])
    y = np.hstack([np.ones(n), np.zeros(n)]).astype(int)

    return X, y


def flip_labels(y, probability):
    """Randomly flip binary labels with the given probability."""
    flipped = y.copy()
    mask = np.random.rand(len(y)) < probability
    flipped[mask] ^= 1
    return flipped


def decision_line(weights, x_limits):
    """Return points for plotting a 2D Perceptron decision boundary."""
    if weights is None or abs(weights[2]) < 1e-8:
        return None, None

    x1 = np.linspace(x_limits[0], x_limits[1], 200)
    x2 = -(weights[0] + weights[1] * x1) / weights[2]

    return x1, x2
