from __future__ import annotations

import torch
import torch.nn as nn

from models.base import BaseModel


class ConvAutoEncoder(BaseModel):
    """Convolutional autoencoder for 3-channel automotive images."""

    def __init__(self, latent_dim: int = 64, base_channels: int = 32, image_size: int = 64):
        super().__init__()
        if image_size < 16 or image_size % 8 != 0:
            raise ValueError(f"image_size must be >= 16 and divisible by 8, got {image_size}")
        if latent_dim <= 0 or base_channels <= 0:
            raise ValueError("latent_dim and base_channels must be positive")

        c = base_channels
        self.feat_size = image_size // 8
        flat_dim = c * 4 * self.feat_size * self.feat_size

        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.to_latent = nn.Linear(flat_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, flat_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = h.flatten(1)
        return self.to_latent(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z)
        h = h.view(z.size(0), -1, self.feat_size, self.feat_size)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)
