# Perceptron Experiments: Noise, Robustness and Iris Classification

This project analyzes the behavior of the Perceptron algorithm under different experimental conditions, including synthetic noisy datasets and the real-world Iris dataset.

The project was originally developed as a Data Mining assignment and has been reorganized into a clean machine learning project suitable for GitHub and CV presentation.

## Features

- Perceptron algorithm implemented from scratch
- Synthetic dataset generation
- Gaussian noise variance experiments
- Label noise experiments
- Binary classification on the Iris dataset
- Decision boundary visualization
- Error rate analysis
- Experimental results visualized with plots

## Experiments

### 1. Noise Variance Experiment

In this experiment, two-class synthetic datasets are generated using different variance values. As the variance increases, the two classes overlap more, making linear separation more difficult.

Tested variance values:

- 0.05
- 0.25
- 0.50
- 0.75

The goal is to observe how the classification performance of the Perceptron changes as feature noise increases.

### 2. Label Noise Experiment

In this experiment, class labels are randomly flipped with different probabilities. This simulates incorrectly labeled training data and shows how sensitive the Perceptron is to label noise.

Tested label flipping probabilities:

- 0%
- 5%
- 10%
- 20%

The results show that even a small amount of label noise can significantly reduce model performance.

### 3. Iris Dataset Classification

In this part, the Iris dataset is used for binary classification between Setosa and Versicolor classes.

All four features are used for training and testing. The Perceptron achieves strong performance because these two classes are linearly separable in the feature space.

## Key Findings

- The Perceptron performs well on linearly separable datasets.
- Classification error increases as feature noise increases.
- Incorrect labels significantly reduce model performance.
- The Perceptron has limited performance when classes are not linearly separable.
- Setosa and Versicolor classes in the Iris dataset can be successfully separated using the Perceptron.

## Technologies Used

- Python 3
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
perceptron-data-mining/
│
├── README.md
├── requirements.txt
├── main.py
├── perceptron.py
├── utils.py
│
├── experiments/
│   ├── __init__.py
│   ├── noise_variance.py
│   ├── label_noise.py
│   └── iris_classification.py
│
├── outputs/
│   └── .gitkeep
│
└── report/
    └── DataMining_Assignment2_Report.pdf
```

## Installation

After downloading the project, install the required libraries with:

```bash
pip install -r requirements.txt
```

## Usage

Run all experiments:

```bash
python main.py
```

Run the full 50-run setting used in the assignment report:

```bash
python main.py --runs 50
```

Run a specific experiment:

```bash
python main.py --experiment noise
python main.py --experiment label
python main.py --experiment iris
```

Run a specific experiment with 50 repeated runs:

```bash
python main.py --experiment noise --runs 50
python main.py --experiment label --runs 50
```

## Outputs

When the program runs, generated plots are saved in the `outputs/` directory.

Generated outputs include:

- Noise variance decision boundary plots
- Noise variance error plot
- Label noise decision boundary plots
- Label noise error plot
- Iris dataset visualization
- Iris binary classification visualization

## Report

The detailed assignment report is available in the `report/` folder:

[DataMining_Assignment2_Report.pdf](./report/DataMining_Assignment2_Report.pdf)

## CV Summary

This project can be listed on a CV as:

**Perceptron-Based Classification Experiments | Python, NumPy, Scikit-learn**

- Implemented the Perceptron algorithm from scratch
- Designed experiments using synthetic noisy datasets
- Analyzed the effects of feature noise and label noise on classification performance
- Applied the model to the Iris dataset for binary classification
- Visualized decision boundaries and error trends using Matplotlib

## Future Improvements

- Add Logistic Regression and SVM comparisons
- Add confusion matrix, precision and recall metrics
- Extend the project to multi-class classification
- Improve visualizations and experiment reporting

## Notes

The default run count is set to 20 so the project can be executed quickly on most computers. The original assignment report used 50 repeated runs for the noise experiments. To reproduce that setting, use `--runs 50`.

## Authors

Mert Kaymak  
Utkan Onur Ozbedel
