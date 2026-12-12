from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def _build_sinusoidal_pe(seq_len: int, embed_dim: int, device: torch.device) -> torch.Tensor:
    """Create sinusoidal positional encodings of shape (1, seq_len, embed_dim)."""
    pos = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / embed_dim)
    )
    pe = torch.zeros(seq_len, embed_dim, dtype=torch.float32, device=device)
    pe[:, 0::2] = torch.sin(pos * div_term)
    if embed_dim > 1:
        cos_len = pe[:, 1::2].size(1)
        pe[:, 1::2] = torch.cos(pos * div_term[:cos_len])
    return pe.unsqueeze(0)


class TelemetryAttentionModel(nn.Module):
    """Transformer-style self-attention model for telemetry forecasting and anomaly detection."""

    def __init__(
        self,
        num_features: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        ff_dim: int = 128,
    ):
        super().__init__()
        if num_features <= 0 or embed_dim <= 0 or num_heads <= 0 or ff_dim <= 0:
            raise ValueError("Model dimensions must be positive integers")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.embed_dim = embed_dim
        self.input_proj = nn.Linear(num_features, embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ff_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.reg_head = nn.Linear(embed_dim, 1)
        self.cls_head = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        pe = _build_sinusoidal_pe(seq_len, self.embed_dim, x.device)
        h = self.input_proj(x) + pe
        attn_out, attn_weights = self.attn(h, h, h, need_weights=True)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ff(h))
        # Combine global sequence representation with the latest timestep
        pooled = 0.5 * h.mean(dim=1) + 0.5 * h[:, -1, :]
        temp_pred = self.reg_head(pooled).squeeze(-1)
        anomaly_logit = self.cls_head(pooled).squeeze(-1)
        return temp_pred, anomaly_logit, attn_weights
