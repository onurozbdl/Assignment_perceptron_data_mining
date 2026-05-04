import argparse

from experiments.noise_variance import run_noise_experiment
from experiments.label_noise import run_label_noise_experiment
from experiments.iris_classification import run_iris_classification


def main():
    parser = argparse.ArgumentParser(description="Perceptron Data Mining Experiments")
    parser.add_argument(
        "--experiment",
        choices=["all", "noise", "label", "iris"],
        default="all",
        help="Choose which experiment to run",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Number of repeated runs for noise experiments. Use --runs 50 to reproduce the report setting.",
    )

    args = parser.parse_args()

    if args.experiment in ["all", "noise"]:
        run_noise_experiment(n_runs=args.runs)

    if args.experiment in ["all", "label"]:
        run_label_noise_experiment(n_runs=args.runs)

    if args.experiment in ["all", "iris"]:
        run_iris_classification()

    print("\nAll selected experiments completed. Outputs are saved in the outputs folder.")


if __name__ == "__main__":
    main()
