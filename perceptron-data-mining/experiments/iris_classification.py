import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from perceptron import Perceptron
from utils import OUTPUT_DIR, decision_line


def run_iris_classification():
    np.random.seed(42)

    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    print("\nIris Dataset")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples : {len(X_test)}")

    # Visualize the first two features for all three classes
    fig, ax = plt.subplots(figsize=(8, 6))

    markers = ["o", "s", "^"]
    labels = ["Setosa", "Versicolor", "Virginica"]

    for class_id, marker, label in zip(range(3), markers, labels):
        idx = y_train == class_id
        ax.scatter(
            X_train[idx, 0],
            X_train[idx, 1],
            label=label,
            marker=marker,
            s=60,
            edgecolors="k",
            alpha=0.85,
        )

    ax.set_xlabel("Sepal Length (cm)")
    ax.set_ylabel("Sepal Width (cm)")
    ax.set_title("Iris Training Set: Sepal Length vs Sepal Width")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "iris_training_set.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Binary classification: Setosa (0) vs Versicolor (1)
    train_mask = y_train != 2
    test_mask = y_test != 2

    X_train_binary = X_train[train_mask]
    y_train_binary = y_train[train_mask]

    X_test_binary = X_test[test_mask]
    y_test_binary = y_test[test_mask]

    model = Perceptron(max_iter=500).fit(X_train_binary, y_train_binary)

    train_error = model.error_rate(X_train_binary, y_train_binary)
    test_error = model.error_rate(X_test_binary, y_test_binary)

    print("\nSetosa vs Versicolor")
    print(f"Training error: {train_error:.4f} ({train_error * 100:.1f}%)")
    print(f"Test error    : {test_error:.4f} ({test_error * 100:.1f}%)")

    # 2D visualization using only sepal length and sepal width
    model_2d = Perceptron(max_iter=500).fit(X_train_binary[:, :2], y_train_binary)

    fig, ax = plt.subplots(figsize=(8, 6))

    for class_id, marker, label in zip([0, 1], ["o", "s"], ["Setosa", "Versicolor"]):
        ax.scatter(
            X_train_binary[y_train_binary == class_id, 0],
            X_train_binary[y_train_binary == class_id, 1],
            marker=marker,
            s=70,
            edgecolors="k",
            alpha=0.85,
            label=f"{label} train",
        )

        ax.scatter(
            X_test_binary[y_test_binary == class_id, 0],
            X_test_binary[y_test_binary == class_id, 1],
            marker=marker,
            s=90,
            edgecolors="gold",
            alpha=0.85,
            label=f"{label} test",
        )

    x_limits = (X_train_binary[:, 0].min() - 0.3, X_train_binary[:, 0].max() + 0.3)
    x1, x2 = decision_line(model_2d.weights, x_limits)

    if x1 is not None:
        ax.plot(x1, x2, "k--", linewidth=2, label="Decision boundary")

    ax.set_xlabel("Sepal Length (cm)")
    ax.set_ylabel("Sepal Width (cm)")
    ax.set_title(
        f"Iris: Setosa vs Versicolor\n"
        f"Train error = {train_error * 100:.1f}%, Test error = {test_error * 100:.1f}%"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "iris_setosa_vs_versicolor.png", dpi=150, bbox_inches="tight")
    plt.close()
