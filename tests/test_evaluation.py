from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluation.metrics import binary_accuracy_from_logits, mae_metric, mse_metric
from evaluation.visualizations import (
    save_attention_heatmap,
    save_generated_grid,
    save_reconstruction_grid,
)
from scripts.evaluate import _select_eval_loader


def test_metrics() -> None:
    pred = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([1.0, 3.0, 5.0])
    assert abs(mse_metric(pred, target) - (0.0 + 1.0 + 4.0) / 3.0) < 1e-6
    assert abs(mae_metric(pred, target) - 1.0) < 1e-6

    logits = torch.tensor([2.0, -2.0, 0.5, -0.5])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert binary_accuracy_from_logits(logits, labels) == 1.0


def test_visualizations_create_files(tmp_path: Path) -> None:
    imgs = torch.randn(4, 3, 64, 64).clamp(-1, 1)
    recon_path = tmp_path / "recon.png"
    gen_path = tmp_path / "gen.png"
    att_path = tmp_path / "att.png"

    save_reconstruction_grid(imgs, imgs, recon_path, max_items=4)
    save_generated_grid(imgs, gen_path, nrow=2)
    save_attention_heatmap(torch.rand(2, 10, 10), att_path)

    assert recon_path.exists() and recon_path.stat().st_size > 0
    assert gen_path.exists() and gen_path.stat().st_size > 0
    assert att_path.exists() and att_path.stat().st_size > 0


def test_select_eval_loader_fallback() -> None:
    empty = DataLoader(TensorDataset(torch.empty(0, 2)), batch_size=2)
    non_empty = DataLoader(TensorDataset(torch.ones(2, 2)), batch_size=2)
    split_name, selected = _select_eval_loader({"test": empty, "val": empty, "train": non_empty})
    assert split_name == "train"
    assert selected is non_empty
