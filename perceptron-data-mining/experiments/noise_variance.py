import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from perceptron import Perceptron
from utils import OUTPUT_DIR, generate_dataset, decision_line


def run_noise_experiment(n_runs=20):
    np.random.seed(42)

    sigma2_values = [0.05, 0.25, 0.50, 0.75]

    mean_errors = []
    std_errors = []
    examples = {}

    for sigma2 in sigma2_values:
        run_errors = []

        for _ in range(n_runs):
            X, y = generate_dataset(sigma2)
            model = Perceptron().fit(X, y)
            run_errors.append(model.error_rate(X, y))

        mean_errors.append(np.mean(run_errors))
        std_errors.append(np.std(run_errors))

        X, y = generate_dataset(sigma2)
        model = Perceptron().fit(X, y)
        examples[sigma2] = (X, y, model)

    print("\nNoise Variance Experiment")
    print(f"{'sigma^2':<10} {'mean error':<14} {'std':<14}")
    for sigma2, mean, std in zip(sigma2_values, mean_errors, std_errors):
        print(f"{sigma2:<10} {mean:<14.4f} {std:<14.4f}")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Noise Variance Experiment: Decision Boundaries")

    for ax, sigma2 in zip(axes, sigma2_values):
        X, y, model = examples[sigma2]
        colors = ["red" if label == 1 else "blue" for label in y]

        ax.scatter(X[:, 0], X[:, 1], c=colors, alpha=0.6, s=20)

        x_limits = (X[:, 0].min() - 0.5, X[:, 0].max() + 0.5)
        x1, x2 = decision_line(model.weights, x_limits)

        if x1 is not None:
            ax.plot(x1, x2, "k-", linewidth=2)

        ax.set_title(f"sigma^2 = {sigma2}")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_ylim(-4, 4)

        ax.legend(
            handles=[
                Patch(color="red", label="Class 1"),
                Patch(color="blue", label="Class 0"),
            ],
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "noise_variance_decision_boundaries.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(
        sigma2_values,
        mean_errors,
        yerr=std_errors,
        fmt="o-",
        capsize=7,
        linewidth=2,
        markersize=7,
        label="Mean error ± std",
    )

    ax.set_xlabel("Noise Variance (sigma^2)")
    ax.set_ylabel("Error Rate")
    ax.set_title("Mean Error vs Noise Variance")
    ax.set_xticks(sigma2_values)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "noise_variance_error.png", dpi=150, bbox_inches="tight")
    plt.close()
