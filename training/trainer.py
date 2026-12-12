from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from torch import nn

from training.losses import ae_loss, attention_multitask_loss, vae_loss
from utils.checkpoints import save_checkpoint
from utils.logging import append_metrics


class Trainer:
    """Unified trainer for AE, VAE, DCGAN, and Telemetry Attention phases."""

    def __init__(self, cfg: Dict, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.phase = cfg["phase"]
        self.artifact_dir = Path(cfg["artifact_root"]) / self.phase
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def _run_ae_or_vae_epoch(self, model: nn.Module, loader, optimizer=None) -> float:
        train_mode = optimizer is not None
        model.train(mode=train_mode)
        total_loss = 0.0
        batches = 0
        grad_clip = float(self.cfg["train"].get("grad_clip", 0.0))

        with torch.set_grad_enabled(train_mode):
            for x, _ in loader:
                x = x.to(self.device)
                if train_mode:
                    optimizer.zero_grad()
                if self.phase == "ae":
                    recon = model(x)
                    loss = ae_loss(recon, x)
                else:
                    recon, mu, logvar = model(x)
                    loss, _, _ = vae_loss(
                        recon, x, mu, logvar, beta=self.cfg["loss"]["beta_kl"]
                    )
                if train_mode:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                total_loss += loss.item()
                batches += 1
        return total_loss / max(1, batches)

    def _run_attention_epoch(self, model: nn.Module, loader, optimizer=None) -> float:
        train_mode = optimizer is not None
        model.train(mode=train_mode)
        total_loss = 0.0
        batches = 0
        grad_clip = float(self.cfg["train"].get("grad_clip", 0.0))

        with torch.set_grad_enabled(train_mode):
            for x, y_temp, y_anom in loader:
                x = x.to(self.device)
                y_temp = y_temp.to(self.device)
                y_anom = y_anom.to(self.device)
                if train_mode:
                    optimizer.zero_grad()
                pred_temp, pred_logit, _ = model(x)
                loss, _, _ = attention_multitask_loss(
                    pred_temp,
                    y_temp,
                    pred_logit,
                    y_anom,
                    self.cfg["loss"]["lambda_regression"],
                    self.cfg["loss"]["lambda_classification"],
                )
                if train_mode:
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                total_loss += loss.item()
                batches += 1
        return total_loss / max(1, batches)

    def _run_dcgan_epoch(
        self, generator: nn.Module, discriminator: nn.Module, loader, opt_g, opt_d
    ):
        generator.train()
        discriminator.train()
        criterion = nn.BCELoss()
        total_g = 0.0
        total_d = 0.0
        batches = 0
        latent_dim = self.cfg["model"]["latent_dim"]
        grad_clip = float(self.cfg["train"].get("grad_clip", 0.0))

        for real, _ in loader:
            real = real.to(self.device)
            bsz = real.size(0)
            real_label = torch.full((bsz,), 0.9, device=self.device)
            fake_label = torch.zeros(bsz, device=self.device)

            opt_d.zero_grad()
            out_real = discriminator(real)
            loss_real = criterion(out_real, real_label)

            noise = torch.randn(bsz, latent_dim, 1, 1, device=self.device)
            fake = generator(noise)
            out_fake = discriminator(fake.detach())
            loss_fake = criterion(out_fake, fake_label)
            loss_d = loss_real + loss_fake
            loss_d.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
            opt_d.step()

            opt_g.zero_grad()
            out_fake_for_g = discriminator(fake)
            target_for_g = torch.ones(bsz, device=self.device)
            loss_g = criterion(out_fake_for_g, target_for_g)
            loss_g.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
            opt_g.step()

            total_g += loss_g.item()
            total_d += loss_d.item()
            batches += 1

        return total_g / max(1, batches), total_d / max(1, batches)

    def fit(self, model_or_models, loaders: Dict[str, torch.utils.data.DataLoader], optimizers) -> float:
        """Train for configured epochs, logging metrics and saving the best checkpoint."""
        if len(loaders["train"]) == 0:
            raise ValueError("Training loader is empty; cannot train.")

        epochs = int(self.cfg["train"]["epochs"])
        print_every = max(1, int(self.cfg.get("logging", {}).get("print_every", 1)))
        metrics_path = self.artifact_dir / "metrics.csv"

        has_val = len(loaders.get("val", [])) > 0
        best_val = float("inf")

        for epoch in range(1, epochs + 1):
            if self.phase in {"ae", "vae"}:
                train_loss = self._run_ae_or_vae_epoch(model_or_models, loaders["train"], optimizers)
                val_loss = (
                    self._run_ae_or_vae_epoch(model_or_models, loaders["val"], optimizer=None)
                    if has_val
                    else train_loss
                )
                row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
                monitor_loss = val_loss
            elif self.phase == "attention":
                train_loss = self._run_attention_epoch(model_or_models, loaders["train"], optimizers)
                val_loss = (
                    self._run_attention_epoch(model_or_models, loaders["val"], optimizer=None)
                    if has_val
                    else train_loss
                )
                row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
                monitor_loss = val_loss
            else:
                generator, discriminator = model_or_models
                opt_g, opt_d = optimizers
                train_g, train_d = self._run_dcgan_epoch(
                    generator, discriminator, loaders["train"], opt_g, opt_d
                )
                monitor_loss = train_g + train_d
                row = {
                    "epoch": epoch,
                    "train_g": train_g,
                    "train_d": train_d,
                    "val_proxy": monitor_loss,
                }

            append_metrics(metrics_path, row, overwrite=(epoch == 1))

            if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
                summary = ", ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in row.items()
                )
                print(f"[{self.phase}] {summary}")

            if monitor_loss < best_val:
                best_val = monitor_loss
                if self.phase == "dcgan":
                    generator, discriminator = model_or_models
                    save_checkpoint(
                        self.artifact_dir / "best.pt",
                        {
                            "epoch": epoch,
                            "generator": generator.state_dict(),
                            "discriminator": discriminator.state_dict(),
                            "best_val": best_val,
                        },
                    )
                else:
                    save_checkpoint(
                        self.artifact_dir / "best.pt",
                        {
                            "epoch": epoch,
                            "model": model_or_models.state_dict(),
                            "best_val": best_val,
                        },
                    )

        return best_val
