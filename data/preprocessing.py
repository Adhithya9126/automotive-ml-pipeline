from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import random_split
from torchvision import transforms


def build_image_transform(image_size: int) -> transforms.Compose:
    """Build standard preprocessing transforms for automotive RGB images."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def split_lengths(total: int, train_split: float, val_split: float) -> Tuple[int, int, int]:
    """Compute non-negative (train, val, test) split sizes summing to ``total``."""
    if not (0.0 < train_split <= 1.0):
        raise ValueError(f"train_split must be in (0, 1], got {train_split}")
    if not (0.0 <= val_split <= 1.0):
        raise ValueError(f"val_split must be in [0, 1], got {val_split}")
    if train_split + val_split > 1.0 + 1e-9:
        raise ValueError(
            f"train_split + val_split must be <= 1.0, got {train_split + val_split}"
        )

    if total <= 0:
        return 0, 0, 0

    # Ensure at least one sample in the training split when possible to avoid
    # creating zero-length training datasets which cause DataLoader samplers
    # to fail (RandomSampler requires num_samples > 0).
    train_len = max(1, int(total * train_split))

    remaining = total - train_len
    if remaining <= 0:
        return total, 0, 0

    val_len = min(int(total * val_split), remaining)
    test_len = total - train_len - val_len
    return train_len, val_len, test_len


def split_dataset(dataset, train_split: float, val_split: float, seed: int):
    """Deterministically split a dataset into train, validation, and test subsets."""
    train_len, val_len, test_len = split_lengths(len(dataset), train_split, val_split)
    g = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_len, val_len, test_len], generator=g)


def ensure_rgb(path: Path) -> Image.Image:
    """Load an image from disk and convert it to RGB."""
    with Image.open(path) as img:
        return img.convert("RGB")


def simulate_telemetry(
    samples: int, seq_len: int, num_features: int, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic automotive telemetry sequences with thermal anomalies.

    Produces temporally correlated speed, RPM, coolant temperature, and auxiliary
    sensor channels along with next-step temperature targets and binary anomaly labels.
    """
    if samples <= 0 or seq_len <= 0 or num_features <= 0:
        raise ValueError("samples, seq_len, and num_features must be positive integers")

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, seq_len, dtype=np.float32)[None, :]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(samples, 1)).astype(np.float32)

    data = rng.normal(0.0, 1.0, size=(samples, seq_len, num_features)).astype(np.float32)

    # Smooth, physically plausible driving profiles across timesteps
    base_speed = rng.uniform(30.0, 130.0, size=(samples, 1)).astype(np.float32)
    speed = np.clip(
        base_speed + 20.0 * np.sin(t + phase) + rng.normal(0.0, 3.0, size=(samples, seq_len)),
        0.0,
        220.0,
    ).astype(np.float32)

    rpm = np.clip(
        1000.0 + speed * 28.0 + rng.normal(0.0, 120.0, size=(samples, seq_len)),
        600.0,
        7000.0,
    ).astype(np.float32)

    base_temp = rng.uniform(78.0, 92.0, size=(samples, 1)).astype(np.float32)
    drift = np.linspace(0.0, 3.0, seq_len, dtype=np.float32)[None, :]
    temp = np.clip(
        base_temp + 0.04 * (speed - 60.0) + drift + rng.normal(0.0, 0.8, size=(samples, seq_len)),
        60.0,
        130.0,
    ).astype(np.float32)

    data[:, :, 0] = speed
    if num_features > 1:
        data[:, :, 1] = rpm
    if num_features > 2:
        data[:, :, 2] = temp

    # Inject sparse thermal anomalies in the latter half of ~15% of sequences
    anomaly_mask = (rng.random(samples) < 0.15).astype(np.float32)
    spike_start = max(1, seq_len // 2)
    spike_idx = rng.integers(low=spike_start, high=seq_len, size=samples)
    for i in range(samples):
        if anomaly_mask[i] > 0:
            ramp = np.linspace(8.0, 22.0, seq_len - spike_idx[i], dtype=np.float32)
            if num_features > 2:
                data[i, spike_idx[i] :, 2] += ramp
            else:
                data[i, spike_idx[i] :, -1] += ramp

    temp_idx = 2 if num_features > 2 else num_features - 1
    next_temp = (
        data[:, -1, temp_idx]
        + 0.25 * (data[:, -1, temp_idx] - data[:, max(0, seq_len - 2), temp_idx])
        + rng.normal(0.0, 0.5, size=samples)
    ).astype(np.float32)
    return data, next_temp, anomaly_mask


def load_telemetry_csv(
    csv_path: str | Path, seq_len: int, num_features: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real automotive telemetry from a CSV file into windowed sequences.

    Expects numeric columns (at least ``seq_len + 1`` rows). Optional columns named
    ``anomaly`` / ``label`` are used for binary anomaly labels, and a column named
    ``temp`` / ``temperature`` / ``coolant_temp`` (or feature index 2) is used as the
    next-step temperature regression target.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Telemetry CSV has no header: {path}")

        rows = list(reader)

    if len(rows) < seq_len + 1:
        raise ValueError(
            f"Telemetry CSV requires at least {seq_len + 1} rows, found {len(rows)}"
        )

    label_cols = {"anomaly", "label", "is_anomaly"}
    ignore_cols = {"timestamp", "time", "date", "datetime", "id"}
    label_col = next((c for c in reader.fieldnames if c.lower() in label_cols), None)

    feature_cols: List[str] = []
    for col in reader.fieldnames:
        if col == label_col or col.lower() in ignore_cols:
            continue
        try:
            float(rows[0][col])
            feature_cols.append(col)
        except (TypeError, ValueError):
            continue

    if not feature_cols:
        raise ValueError(f"No numeric feature columns found in telemetry CSV: {path}")

    raw_features = np.array(
        [[float(r[col]) for col in feature_cols] for r in rows], dtype=np.float32
    )
    if raw_features.shape[1] < num_features:
        pad = np.zeros((len(rows), num_features - raw_features.shape[1]), dtype=np.float32)
        features = np.concatenate([raw_features, pad], axis=1)
    else:
        features = raw_features[:, :num_features]

    temp_candidates = {"temp", "temperature", "coolant_temp", "engine_temp"}
    temp_idx = next(
        (i for i, col in enumerate(feature_cols[:num_features]) if col.lower() in temp_candidates),
        min(2, num_features - 1),
    )

    if label_col is not None:
        labels = np.array([float(r[label_col]) for r in rows], dtype=np.float32)
    else:
        # Derive simple z-score anomaly indicator if no label column exists
        temp_series = features[:, temp_idx]
        std = float(np.std(temp_series)) or 1.0
        labels = (np.abs(temp_series - float(np.mean(temp_series))) > 2.5 * std).astype(np.float32)

    windows = []
    next_temps = []
    window_anoms = []
    for i in range(len(rows) - seq_len):
        windows.append(features[i : i + seq_len])
        next_temps.append(features[i + seq_len, temp_idx])
        window_anoms.append(float(np.max(labels[i : i + seq_len + 1]) > 0.5))

    return (
        np.stack(windows).astype(np.float32),
        np.array(next_temps, dtype=np.float32),
        np.array(window_anoms, dtype=np.float32),
    )
