from __future__ import annotations

import random

import numpy as np
import torch


def resolve_device(preferred: str = "cpu") -> torch.device:
    """Resolve PyTorch execution device, falling back to CPU if CUDA is unavailable."""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
