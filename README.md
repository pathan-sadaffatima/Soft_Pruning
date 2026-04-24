# Self-Pruning Neural Networks for CIFAR-10 Classification

## Introduction

This project explores self-pruning neural networks using a learnable gating mechanism. The goal is to train models that automatically identify and suppress less important connections, producing sparser networks while maintaining strong predictive performance. This approach can reduce model complexity, memory usage, and computational cost.

## Problem Statement

Deep neural networks often contain many redundant parameters. This can increase inference latency, memory requirements, and energy consumption, and may also contribute to overfitting. This project addresses that issue by integrating pruning directly into the model architecture.

## Solution Approach

### 1) Prunable Layers

Custom `PrunableLinear` and `PrunableConv2d` layers are used. Each weight has an associated learnable `gate_score`. Applying a sigmoid to these scores produces gate values in [0, 1]. The effective weights are computed by multiplying original weights with their gates, allowing the network to learn which connections should be suppressed.

### 2) Sparsity Regularization

An L1 regularization term is added on `sigmoid(gate_scores)` to encourage sparse gating:

`loss = classification_loss + lambda_val * sparsity_loss(model)`

Higher values of `lambda_val` typically increase sparsity but can reduce accuracy.

### 3) Model Architectures

- `PrunableCNN`: A baseline CNN built with `PrunableConv2d` and `PrunableLinear` layers.
- `PrunableResNet18`: A ResNet-18 variant where residual block convolutions are replaced with `PrunableConv2d`.

### 4) Training and Evaluation

Models are trained on CIFAR-10 with data augmentation (random crops and horizontal flips) for 10 epochs. Performance is reported using:

- Test accuracy
- Sparsity level (percentage of gates below a threshold of `1e-2`)

## Results

`PrunableResNet18` consistently outperformed `PrunableCNN` across tested sparsity strengths.

| Model | Lambda | Test Accuracy (%) | Sparsity Level (%) |
|---|---:|---:|---:|
| PrunableCNN | 1e-05 | 52.98 | 1.22 |
| PrunableCNN | 1e-04 | 50.66 | 1.56 |
| PrunableCNN | 1e-03 | 45.98 | 1.68 |
| PrunableResNet18 | 1e-05 | 85.51 | 1.18 |
| PrunableResNet18 | 1e-04 | 84.40 | 1.64 |
| PrunableResNet18 | 1e-03 | 83.20 | 1.72 |

Best result: `PrunableResNet18` reached 85.51% test accuracy at `lambda = 1e-05`, indicating an effective balance between performance and sparsity.

## Gate Value Distribution (Best Model)

For the best `PrunableResNet18` run (`lambda = 1e-05`, accuracy 85.51%, sparsity 1.18%), the gate distribution shows many values near zero (pruned connections) and many near one (active connections), which is expected for successful soft pruning.

## How to Run

1. Open this project folder in Jupyter or Colab.
2. Install dependencies:
	- `torch`
	- `torchvision`
	- `matplotlib`
	- `numpy`
3. Run all cells in `soft_pruning.ipynb`.

The notebook will:

- Train `PrunableCNN` for multiple lambda values.
- Train `PrunableResNet18` for multiple lambda values.
- Print a summary of results.
- Plot a gate-value histogram for the best model.
