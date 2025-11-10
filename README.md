# Overfitting and Regularization Lab

This repository demonstrates the concepts of overfitting and regularization in machine learning through practical Python implementations.

## Contents

1. **Overfitting Demonstration** (`overfitting_demo.py`)
   - Shows how complex models can memorize training data but fail to generalize
   - Compares polynomial regression of different degrees

2. **Regularization Techniques** (`regularization_demo.py`)
   - Implements L1 (Lasso), L2 (Ridge), and Elastic Net regularization
   - Compares their effects on model complexity and feature selection

3. **Cross-Validation** (`cross_validation_demo.py`)
   - Demonstrates using cross-validation to find optimal regularization parameters
   - Shows learning curves and validation curves

## Key Concepts Demonstrated

- **Overfitting**: When models learn noise instead of signal
- **Bias-Variance Tradeoff**: Balancing model complexity
- **L1 Regularization (Lasso)**: Feature selection through sparsity
- **L2 Regularization (Ridge)**: Coefficient shrinkage without sparsity
- **Elastic Net**: Combination of L1 and L2 regularization
- **Cross-Validation**: Proper technique for hyperparameter tuning

## Installation

```bash
pip install -r requirements.txt