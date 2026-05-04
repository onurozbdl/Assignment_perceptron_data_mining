import numpy as np


class Perceptron:
    """Simple binary Perceptron classifier implemented from scratch."""

    def __init__(self, learning_rate=0.1, max_iter=300):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.weights = None

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Add bias column
        X_bias = np.hstack([np.ones((n_samples, 1)), X])
        self.weights = np.zeros(n_features + 1)

        for _ in range(self.max_iter):
            errors = 0

            for xi, yi in zip(X_bias, y):
                y_pred = 1 if np.dot(self.weights, xi) >= 0 else 0
                update = self.learning_rate * (yi - y_pred)
                self.weights += update * xi

                if update != 0:
                    errors += 1

            if errors == 0:
                break

        return self

    def predict(self, X):
        X_bias = np.hstack([np.ones((X.shape[0], 1)), X])
        return (np.dot(X_bias, self.weights) >= 0).astype(int)

    def error_rate(self, X, y):
        predictions = self.predict(X)
        return np.mean(predictions != y)
