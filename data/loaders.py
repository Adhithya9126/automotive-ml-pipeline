from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from data.preprocessing import build_image_transform, ensure_rgb, simulate_telemetry, split_dataset


class CarImageDataset(Dataset):
    def __init__(self, root_dir: str, image_size: int, subset_ratio: float = 1.0):
        self.root = Path(root_dir)
        self.transform = build_image_transform(image_size)
        self.paths: List[Path] = []
        if self.root.exists():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                self.paths.extend(self.root.rglob(ext))
        self.paths = sorted(self.paths)

        if self.paths and 0 < subset_ratio < 1.0:
            keep = max(1, int(len(self.paths) * subset_ratio))
            self.paths = self.paths[:keep]

        self.synthetic_mode = len(self.paths) == 0
        self.synthetic_size = 500 if self.synthetic_mode else 0

    def __len__(self) -> int:
        return self.synthetic_size if self.synthetic_mode else len(self.paths)

    def __getitem__(self, idx: int):
        if self.synthetic_mode:
            img = torch.rand(3, 64, 64) * 2 - 1
            return img, 0
        img = ensure_rgb(self.paths[idx])
        return self.transform(img), 0


class TelemetryDataset(Dataset):
    def __init__(self, x: np.ndarray, next_temp: np.ndarray, anomaly: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.next_temp = torch.tensor(next_temp, dtype=torch.float32)
        self.anomaly = torch.tensor(anomaly, dtype=torch.float32)

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int):
        return self.x[idx], self.next_temp[idx], self.anomaly[idx]


def _subset_to_loader(subset: Subset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def build_image_loaders(cfg: Dict) -> Dict[str, DataLoader]:
    dcfg = cfg["data"]["image"]
    tcfg = cfg["train"]
    dataset = CarImageDataset(
        root_dir=dcfg["root_dir"],
        image_size=dcfg["image_size"],
        subset_ratio=dcfg.get("subset_ratio", 1.0),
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
    tdcfg = cfg["data"]["telemetry"]
    tcfg = cfg["train"]
    x, y_temp, y_anom = simulate_telemetry(
        samples=tdcfg["samples"],
        seq_len=tdcfg["seq_len"],
        num_features=tdcfg["num_features"],
        seed=cfg["seed"],
    )
    dataset = TelemetryDataset(x, y_temp, y_anom)
    train_ds, val_ds, test_ds = split_dataset(
        dataset,
        train_split=cfg["data"]["image"]["train_split"],
        val_split=cfg["data"]["image"]["val_split"],
        seed=cfg["seed"],
    )
    return {
        "train": _subset_to_loader(train_ds, tcfg["batch_size"], cfg["num_workers"], True),
        "val": _subset_to_loader(val_ds, tcfg["batch_size"], cfg["num_workers"], False),
        "test": _subset_to_loader(test_ds, tcfg["batch_size"], cfg["num_workers"], False),
    }
