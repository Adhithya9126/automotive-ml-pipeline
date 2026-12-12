from __future__ import annotations

import torch
import torch.nn as nn


class BaseModel(nn.Module):
    """Abstract base class for encoder-decoder generative models."""

    def encode(self, x: torch.Tensor):
        """Encode input tensor into a latent representation."""
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation back into input space."""
        raise NotImplementedError
