from __future__ import annotations

import torch
import torch.nn.functional as F


def ae_loss(recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(recon, x)


def vae_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0):
    recon_term = F.mse_loss(recon, x)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_term + beta * kld, recon_term, kld


def attention_multitask_loss(
    pred_temp: torch.Tensor,
    true_temp: torch.Tensor,
    pred_logit: torch.Tensor,
    true_anomaly: torch.Tensor,
    lambda_regression: float,
    lambda_classification: float,
):
    reg = F.mse_loss(pred_temp, true_temp)
    cls = F.binary_cross_entropy_with_logits(pred_logit, true_anomaly)
    total = lambda_regression * reg + lambda_classification * cls
    return total, reg, cls
