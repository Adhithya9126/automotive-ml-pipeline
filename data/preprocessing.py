from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import random_split
from torchvision import transforms


def build_image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def split_lengths(total: int, train_split: float, val_split: float) -> Tuple[int, int, int]:
    train_len = int(total * train_split)
    val_len = int(total * val_split)
    test_len = total - train_len - val_len
    return train_len, val_len, test_len


def split_dataset(dataset, train_split: float, val_split: float, seed: int):
    train_len, val_len, test_len = split_lengths(len(dataset), train_split, val_split)
    g = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_len, val_len, test_len], generator=g)


def ensure_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def simulate_telemetry(samples: int, seq_len: int, num_features: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 1, size=(samples, seq_len, num_features)).astype(np.float32)
    speed = np.clip(80 + 30 * rng.normal(size=(samples, seq_len)), 0, 220)
    rpm = np.clip(1800 + 600 * rng.normal(size=(samples, seq_len)), 600, 7000)
    temp = np.clip(85 + 5 * rng.normal(size=(samples, seq_len)), 60, 130)

    data[:, :, 0] = speed
    if num_features > 1:
        data[:, :, 1] = rpm
    if num_features > 2:
        data[:, :, 2] = temp

    # Inject sparse anomalies to train a binary anomaly head.
    anomaly_mask = (rng.random(samples) < 0.1).astype(np.float32)
    spike_idx = rng.integers(low=max(1, seq_len // 2), high=seq_len, size=samples)
    for i in range(samples):
        if anomaly_mask[i] > 0:
            data[i, spike_idx[i] :, 2] += rng.uniform(10, 20)

    next_temp = data[:, -1, 2] + rng.normal(0, 1, size=samples)
    next_temp = next_temp.astype(np.float32)
    return data, next_temp, anomaly_mask.astype(np.float32)
