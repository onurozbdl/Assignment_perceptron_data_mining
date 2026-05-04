import numpy as np
import matplotlib.pyplot as plt

from perceptron import Perceptron
from utils import OUTPUT_DIR, generate_dataset, flip_labels, decision_line


def run_label_noise_experiment(n_runs=20):
    np.random.seed(42)

    X_base, y_base = generate_dataset(0.15)
    flip_probabilities = [0.0, 0.05, 0.10, 0.20]

    mean_errors = []
    variances = []
    examples = {}

    for probability in flip_probabilities:
        run_errors = []

        for _ in range(n_runs):
            noisy_labels = flip_labels(y_base, probability)
            model = Perceptron().fit(X_base, noisy_labels)

            # Error is measured against original true labels
            run_errors.append(model.error_rate(X_base, y_base))

        mean_errors.append(np.mean(run_errors))
        variances.append(np.var(run_errors))

        noisy_labels = flip_labels(y_base, probability)
        model = Perceptron().fit(X_base, noisy_labels)
        examples[probability] = (noisy_labels, model)

    print("\nLabel Noise Experiment")
    print(f"{'p':<8} {'mean error':<14} {'variance':<14}")
    for probability, mean, variance in zip(flip_probabilities, mean_errors, variances):
        print(f"{int(probability * 100)}%{'':<5} {mean:<14.4f} {variance:<14.6f}")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Label Noise Experiment: Decision Boundaries")

    for ax, probability in zip(axes, flip_probabilities):
        noisy_labels, model = examples[probability]
        colors = ["red" if label == 1 else "blue" for label in noisy_labels]

        ax.scatter(X_base[:, 0], X_base[:, 1], c=colors, alpha=0.6, s=20)

        x_limits = (X_base[:, 0].min() - 0.5, X_base[:, 0].max() + 0.5)
        x1, x2 = decision_line(model.weights, x_limits)

        if x1 is not None:
            ax.plot(x1, x2, "k-", linewidth=2)

        ax.set_title(f"p = {int(probability * 100)}%")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_ylim(-3, 3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "label_noise_decision_boundaries.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    std_values = [variance ** 0.5 for variance in variances]

    ax.errorbar(
        [int(p * 100) for p in flip_probabilities],
        mean_errors,
        yerr=std_values,
        fmt="s-",
        capsize=7,
        linewidth=2,
        markersize=7,
        label="Mean error ± std",
    )

    ax.set_xlabel("Flip Probability (%)")
    ax.set_ylabel("Error Rate")
    ax.set_title("Mean Error vs Label Noise")
    ax.set_xticks([0, 5, 10, 20])
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "label_noise_error.png", dpi=150, bbox_inches="tight")
    plt.close()
