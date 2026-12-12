from __future__ import annotations

import csv
from pathlib import Path

import torch
from PIL import Image

from data.loaders import build_image_loaders, build_telemetry_loaders
from models.ae import ConvAutoEncoder
from models.attention import TelemetryAttentionModel
from models.dcgan import Discriminator, Generator
from models.vae import ConvVAE
from training.losses import ae_loss, attention_multitask_loss, vae_loss
from training.trainer import Trainer
from utils.checkpoints import load_checkpoint
from utils.config import load_config


def test_losses() -> None:
    x = torch.zeros(2, 3, 8, 8)
    assert ae_loss(x, x).item() == 0.0

    total, recon, kld = vae_loss(x, x, torch.zeros(2, 4), torch.zeros(2, 4), beta=0.5)
    assert total.item() == 0.0
    assert recon.item() == 0.0
    assert kld.item() == 0.0

    tot, reg, cls = attention_multitask_loss(
        torch.ones(3), torch.ones(3), torch.zeros(3), torch.ones(3), 1.0, 1.0
    )
    assert reg.item() == 0.0
    assert cls.item() > 0.0
    assert tot.item() == cls.item()


def test_trainer_smoke_all_phases(tmp_path: Path) -> None:
    for phase in ("ae", "vae", "dcgan", "attention"):
        cfg = load_config("configs/base.yaml", f"configs/phase_{phase}.yaml")
        cfg["artifact_root"] = str(tmp_path / "artifacts")
        cfg["train"]["epochs"] = 2
        cfg["train"]["batch_size"] = 8
        cfg["data"]["image"]["root_dir"] = str(tmp_path / "missing_imgs")
        cfg["data"]["telemetry"]["samples"] = 40
        cfg["data"]["telemetry"]["seq_len"] = 12

        trainer = Trainer(cfg=cfg, device=torch.device("cpu"))
        if phase in {"ae", "vae", "dcgan"}:
            loaders = build_image_loaders(cfg)
        else:
            loaders = build_telemetry_loaders(cfg)

        if phase == "ae":
            model = ConvAutoEncoder(latent_dim=16, base_channels=8)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            trainer.fit(model, loaders, opt)
        elif phase == "vae":
            model = ConvVAE(latent_dim=16, base_channels=8)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            trainer.fit(model, loaders, opt)
        elif phase == "dcgan":
            gen = Generator(latent_dim=100, base_channels=16)
            disc = Discriminator(base_channels=16)
            opt_g = torch.optim.Adam(gen.parameters(), lr=2e-4)
            opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4)
            trainer.fit((gen, disc), loaders, (opt_g, opt_d))
        else:
            model = TelemetryAttentionModel(num_features=8, embed_dim=16, num_heads=2, ff_dim=32)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            trainer.fit(model, loaders, opt)

        metrics_file = tmp_path / "artifacts" / phase / "metrics.csv"
        ckpt_file = tmp_path / "artifacts" / phase / "best.pt"
        assert metrics_file.exists()
        assert ckpt_file.exists()
        ckpt = load_checkpoint(ckpt_file)
        assert "epoch" in ckpt

        with metrics_file.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2


def test_trainer_overwrites_metrics_and_handles_empty_val(tmp_path: Path) -> None:
    img_dir = tmp_path / "one_car"
    img_dir.mkdir()
    Image.new("RGB", (64, 64), color=(120, 40, 20)).save(img_dir / "car.jpg")

    cfg = load_config("configs/base.yaml", "configs/phase_ae.yaml")
    cfg["artifact_root"] = str(tmp_path / "artifacts")
    cfg["data"]["image"]["root_dir"] = str(img_dir)
    cfg["data"]["image"]["subset_ratio"] = 1.0
    cfg["train"]["epochs"] = 3
    cfg["train"]["batch_size"] = 2

    loaders = build_image_loaders(cfg)
    assert len(loaders["val"]) == 0

    trainer = Trainer(cfg=cfg, device=torch.device("cpu"))
    model = ConvAutoEncoder(latent_dim=8, base_channels=8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    best_val = trainer.fit(model, loaders, opt)
    assert best_val > 0.0

    # Run a second time and verify metrics.csv is overwritten cleanly (3 rows, not 6)
    trainer.fit(model, loaders, opt)
    with (tmp_path / "artifacts" / "ae" / "metrics.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
