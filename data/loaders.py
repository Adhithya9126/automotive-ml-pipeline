from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from data.preprocessing import (
    build_image_transform,
    ensure_rgb,
    load_telemetry_csv,
    simulate_telemetry,
    split_dataset,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class CarImageDataset(Dataset):
    """Dataset of automotive RGB images with automatic synthetic fallback."""

    def __init__(
        self,
        root_dir: str,
        image_size: int,
        subset_ratio: float = 1.0,
        seed: int = 42,
    ):
        self.root = Path(root_dir)
        self.image_size = image_size
        self.seed = seed
        self.transform = build_image_transform(image_size)
        self.paths: List[Path] = []
        if self.root.exists():
            self.paths = sorted(
                p
                for p in self.root.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )

        if self.paths and 0 < subset_ratio < 1.0:
            keep = max(1, int(len(self.paths) * subset_ratio))
            self.paths = self.paths[:keep]

        self.synthetic_mode = len(self.paths) == 0
        self.synthetic_size = 500 if self.synthetic_mode else 0

    def _synthetic_image(self, idx: int) -> torch.Tensor:
        """Generate a deterministic structured synthetic RGB tensor in [-1, 1]."""
        g = torch.Generator().manual_seed(self.seed + idx)
        s = self.image_size
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, s),
            torch.linspace(-1.0, 1.0, s),
            indexing="ij",
        )
        # Create smooth automotive-like silhouette + gradient bands per sample
        cx = (torch.rand(1, generator=g).item() - 0.5) * 0.4
        cy = (torch.rand(1, generator=g).item() - 0.5) * 0.3
        color = torch.rand(3, 1, 1, generator=g) * 1.4 - 0.7
        body = (((xx - cx) / 0.65) ** 2 + ((yy - cy - 0.1) / 0.32) ** 2) < 1.0
        cabin = (((xx - cx) / 0.38) ** 2 + ((yy - cy + 0.18) / 0.22) ** 2) < 1.0
        mask = (body | cabin).float().unsqueeze(0)
        bg = torch.stack([yy * 0.4, xx * 0.2, -yy * 0.3], dim=0)
        noise = torch.randn(3, s, s, generator=g) * 0.05
        img = bg * (1.0 - mask) + color * mask + noise
        return img.clamp(-1.0, 1.0)

    def __len__(self) -> int:
        return self.synthetic_size if self.synthetic_mode else len(self.paths)

    def __getitem__(self, idx: int):
        if self.synthetic_mode:
            return self._synthetic_image(idx), 0
        img = ensure_rgb(self.paths[idx])
        return self.transform(img), 0


class TelemetryDataset(Dataset):
    """Windowed multivariate vehicle telemetry dataset."""

    def __init__(self, x: np.ndarray, next_temp: np.ndarray, anomaly: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.next_temp = torch.tensor(next_temp, dtype=torch.float32)
        self.anomaly = torch.tensor(anomaly, dtype=torch.float32)

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int):
        return self.x[idx], self.next_temp[idx], self.anomaly[idx]


def _subset_to_loader(
    subset: Subset, batch_size: int, num_workers: int, shuffle: bool
) -> DataLoader:
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def build_image_loaders(cfg: Dict) -> Dict[str, DataLoader]:
    """Build train/val/test DataLoaders for automotive image models."""
    dcfg = cfg["data"]["image"]
    tcfg = cfg["train"]
    dataset = CarImageDataset(
        root_dir=dcfg["root_dir"],
        image_size=dcfg["image_size"],
        subset_ratio=dcfg.get("subset_ratio", 1.0),
        seed=cfg.get("seed", 42),
    )
    train_ds, val_ds, test_ds = split_dataset(
        dataset,
        train_split=dcfg["train_split"],
        val_split=dcfg["val_split"],
        seed=cfg["seed"],
    )
    return {
        "train": _subset_to_loader(train_ds, tcfg["batch_size"], cfg["num_workers"], True),
        "val": _subset_to_loader(val_ds, tcfg["batch_size"], cfg["num_workers"], False),
        "test": _subset_to_loader(test_ds, tcfg["batch_size"], cfg["num_workers"], False),
    }


def build_telemetry_loaders(cfg: Dict) -> Dict[str, DataLoader]:
    """Build train/val/test DataLoaders for telemetry forecasting and anomaly detection."""
    tdcfg = cfg["data"]["telemetry"]
    tcfg = cfg["train"]
    default_csv = Path("data/raw/telemetry.csv")
    csv_path_cfg = tdcfg.get("csv_path", "")

    if csv_path_cfg:
        x, y_temp, y_anom = load_telemetry_csv(
            csv_path=csv_path_cfg,
            seq_len=tdcfg["seq_len"],
            num_features=tdcfg["num_features"],
        )
    elif default_csv.exists():
        x, y_temp, y_anom = load_telemetry_csv(
            csv_path=default_csv,
            seq_len=tdcfg["seq_len"],
            num_features=tdcfg["num_features"],
        )
    else:
        x, y_temp, y_anom = simulate_telemetry(
            samples=tdcfg["samples"],
            seq_len=tdcfg["seq_len"],
            num_features=tdcfg["num_features"],
            seed=cfg["seed"],
        )

    train_split = tdcfg.get("train_split", cfg["data"]["image"]["train_split"])
    val_split = tdcfg.get("val_split", cfg["data"]["image"]["val_split"])

    dataset = TelemetryDataset(x, y_temp, y_anom)
    train_ds, val_ds, test_ds = split_dataset(
        dataset,
        train_split=train_split,
        val_split=val_split,
        seed=cfg["seed"],
    )

    # Standardize input features using training split statistics only
    if len(train_ds) > 0:
        train_indices = list(train_ds.indices)
        train_x = dataset.x[train_indices]
        mean = train_x.mean(dim=(0, 1), keepdim=True)
        std = train_x.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
        dataset.x = (dataset.x - mean) / std

    return {
        "train": _subset_to_loader(train_ds, tcfg["batch_size"], cfg["num_workers"], True),
        "val": _subset_to_loader(val_ds, tcfg["batch_size"], cfg["num_workers"], False),
        "test": _subset_to_loader(test_ds, tcfg["batch_size"], cfg["num_workers"], False),
    }
