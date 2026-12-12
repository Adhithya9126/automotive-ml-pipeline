from __future__ import annotations

import torch


def mse_metric(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean squared error between predictions and targets."""
    return torch.mean((pred - target) ** 2).item()


def mae_metric(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean absolute error between predictions and targets."""
    return torch.mean(torch.abs(pred - target)).item()


def binary_accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute binary classification accuracy given raw logits and 0/1 labels."""
    probs = torch.sigmoid(logits)
    preds = (probs >= 0.5).float()
    return (preds == labels).float().mean().item()
