from __future__ import annotations

import torch
import torch.nn as nn


class TelemetryAttentionModel(nn.Module):
    def __init__(self, num_features: int, embed_dim: int = 64, num_heads: int = 4, ff_dim: int = 128):
        super().__init__()
        self.input_proj = nn.Linear(num_features, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ff_dim, embed_dim),
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.reg_head = nn.Linear(embed_dim, 1)
        self.cls_head = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor):
        h = self.input_proj(x)
        attn_out, attn_weights = self.attn(h, h, h, need_weights=True)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ff(h))
        pooled = h.mean(dim=1)
        temp_pred = self.reg_head(pooled).squeeze(-1)
        anomaly_logit = self.cls_head(pooled).squeeze(-1)
        return temp_pred, anomaly_logit, attn_weights
