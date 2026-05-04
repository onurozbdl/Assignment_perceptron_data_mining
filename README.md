# Perceptron Experiments: Noise, Robustness and Iris Classification

This repository contains my Data Mining assignment about the Perceptron algorithm.  
In this project, I implemented a simple Perceptron model and tested how it behaves under different conditions.

The main goal of this assignment was to understand how a linear classifier works, how noise affects classification performance, and how the Perceptron performs on a real dataset such as Iris.

## Project Overview

In this assignment, I worked on three main experiments:

1. Testing the effect of Gaussian noise on synthetic data
2. Testing the effect of randomly flipped labels
3. Applying the Perceptron algorithm to the Iris dataset

The experiments helped me understand the strengths and limitations of the Perceptron algorithm, especially when the data is not perfectly linearly separable.

## Features

- Perceptron algorithm implemented from scratch
- Synthetic dataset generation
- Noise variance experiments
- Label noise experiments
- Iris dataset classification
- Decision boundary visualization
- Error rate calculation
- Basic result analysis with plots

## Experiments

### 1. Noise Variance Experiment

In the first part, I generated synthetic two-class datasets using different variance values.

The tested variance values were:

- 0.05
- 0.25
- 0.50
- 0.75

As the variance increases, the data points of two classes become closer to each other and start to overlap. Because of this, it becomes harder for the Perceptron to separate the classes with a straight line.

This experiment showed that the Perceptron works well when the classes are clearly separable, but its performance decreases when the noise level increases.

### 2. Label Noise Experiment

In the second part, I randomly changed some of the class labels. This was done to simulate incorrectly labeled training data.

The tested label flipping probabilities were:

- 0%
- 5%
- 10%
- 20%

This experiment showed that the Perceptron is sensitive to wrong labels. Even a small amount of label noise can affect the decision boundary and increase the classification error.

### 3. Iris Dataset Classification

In the last part, I used the Iris dataset for a real-world classification example.

I focused on binary classification between:

- Iris Setosa
- Iris Versicolor

All four features of the dataset were used for training and testing. The Perceptron performed well because these two classes are linearly separable in the feature space.

## What I Learned

While working on this assignment, I learned:

- How the Perceptron algorithm updates its weights
- How a decision boundary is formed
- Why linearly separable data is important for Perceptron
- How Gaussian noise affects classification
- How wrong labels can reduce model performance
- How to visualize machine learning results using Matplotlib
- How to organize a small machine learning project for GitHub

## Technologies Used

- Python 3
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
perceptron-data-mining-assignment/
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

After downloading the project, install the required libraries:

```bash
pip install -r requirements.txt
```

## Usage

Run all experiments:

```bash
python main.py
```

Run all experiments with 50 repeated runs, as used in the assignment report:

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

When the program runs, the generated plots are saved in the `outputs/` folder.

The project creates:

- Noise variance decision boundary plots
- Noise variance error plot
- Label noise decision boundary plots
- Label noise error plot
- Iris dataset visualization
- Iris binary classification visualization

## Report

The detailed assignment report is included in the `report/` folder:

[DataMining_Assignment2_Report.pdf](./report/DataMining_Assignment2_Report.pdf)

## Future Improvements

Some possible improvements for this project are:

- Comparing Perceptron with Logistic Regression
- Comparing Perceptron with SVM
- Adding confusion matrix and other evaluation metrics
- Extending the project to multi-class classification
- Improving the plots and result explanations

## Notes

The default number of repeated runs is set to 20 so that the project can run faster on most computers.

In the assignment report, 50 repeated runs were used for the noise experiments. To reproduce that setting, use:

```bash
python main.py --runs 50
```

## Authors

Mert Kaymak  
Utkan Onur Ozbedel
