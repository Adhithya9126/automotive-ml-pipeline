from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.loaders import CarImageDataset, build_image_loaders, build_telemetry_loaders
from data.preprocessing import load_telemetry_csv, simulate_telemetry, split_lengths
from utils.config import load_config


@pytest.mark.parametrize(
    "total,train_split,val_split,expected",
    [
        (0, 0.7, 0.15, (0, 0, 0)),
        (1, 0.7, 0.15, (1, 0, 0)),
        (2, 0.7, 0.15, (1, 0, 1)),
        (10, 0.7, 0.15, (7, 1, 2)),
        (100, 0.7, 0.15, (70, 15, 15)),
    ],
)
def test_split_lengths(total, train_split, val_split, expected) -> None:
    assert split_lengths(total, train_split, val_split) == expected


def test_split_lengths_invalid() -> None:
    with pytest.raises(ValueError):
        split_lengths(10, 0.0, 0.1)
    with pytest.raises(ValueError):
        split_lengths(10, 0.8, 0.3)


def test_car_image_dataset_synthetic_respects_image_size(tmp_path: Path) -> None:
    ds = CarImageDataset(root_dir=str(tmp_path / "empty"), image_size=32, seed=7)
    assert ds.synthetic_mode is True
    assert len(ds) == 500
    img1, label1 = ds[0]
    img2, _ = ds[0]
    assert img1.shape == (3, 32, 32)
    assert label1 == 0
    assert (img1 == img2).all()


def test_car_image_dataset_loads_real_images(tmp_path: Path) -> None:
    for i in range(4):
        im = Image.new("L", (40, 40), color=i * 50)
        im.save(tmp_path / f"car_{i}.PNG")
    ds = CarImageDataset(root_dir=str(tmp_path), image_size=64, subset_ratio=0.5)
    assert ds.synthetic_mode is False
    assert len(ds) == 2
    tensor, _ = ds[0]
    assert tensor.shape == (3, 64, 64)


def test_simulate_telemetry_shapes() -> None:
    x, y_temp, y_anom = simulate_telemetry(samples=50, seq_len=20, num_features=6, seed=123)
    assert x.shape == (50, 20, 6)
    assert y_temp.shape == (50,)
    assert y_anom.shape == (50,)
    assert x.dtype == np.float32


def test_load_telemetry_csv(tmp_path: Path) -> None:
    csv_file = tmp_path / "telemetry.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp", "speed", "rpm", "temp", "anomaly"])
        for i in range(30):
            writer.writerow([f"t{i}", 60 + i, 1500 + i * 10, 80 + 0.1 * i, int(i > 25)])

    x, y_temp, y_anom = load_telemetry_csv(csv_file, seq_len=10, num_features=5)
    assert x.shape == (20, 10, 5)
    assert y_temp.shape == (20,)
    assert y_anom.shape == (20,)
    assert y_anom[-1] == 1.0


def test_build_loaders_with_small_cfg(tmp_path: Path) -> None:
    cfg = load_config("configs/base.yaml", "configs/phase_ae.yaml")
    cfg["data"]["image"]["root_dir"] = str(tmp_path / "missing")
    cfg["train"]["batch_size"] = 16
    img_loaders = build_image_loaders(cfg)
    assert len(img_loaders["train"]) > 0
    assert len(img_loaders["val"]) > 0
    assert len(img_loaders["test"]) > 0

    att_cfg = load_config("configs/base.yaml", "configs/phase_attention.yaml")
    att_cfg["data"]["telemetry"]["samples"] = 100
    att_cfg["data"]["telemetry"]["seq_len"] = 16
    att_loaders = build_telemetry_loaders(att_cfg)
    assert len(att_loaders["train"]) > 0
    assert len(att_loaders["val"]) > 0
    assert len(att_loaders["test"]) > 0
