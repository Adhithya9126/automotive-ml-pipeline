from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.loaders import build_image_loaders, build_telemetry_loaders
from models.ae import ConvAutoEncoder
from models.attention import TelemetryAttentionModel
from models.dcgan import Discriminator, Generator
from models.vae import ConvVAE
from training.trainer import Trainer
from utils.config import load_config
from utils.device import resolve_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train one project phase")
    parser.add_argument("--phase", choices=["ae", "vae", "dcgan", "attention"], required=True)
    parser.add_argument("--base", default="configs/base.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    phase_cfg = f"configs/phase_{args.phase}.yaml"
    cfg = load_config(args.base, phase_cfg)

    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "cpu"))
    trainer = Trainer(cfg=cfg, device=device)

    if args.phase in {"ae", "vae", "dcgan"}:
        loaders = build_image_loaders(cfg)
    else:
        loaders = build_telemetry_loaders(cfg)

    if args.phase == "ae":
        model = ConvAutoEncoder(
            latent_dim=cfg["model"]["latent_dim"], base_channels=cfg["model"]["base_channels"]
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["learning_rate"], weight_decay=cfg["train"]["weight_decay"])
        trainer.fit(model, loaders, opt)
    elif args.phase == "vae":
        model = ConvVAE(
            latent_dim=cfg["model"]["latent_dim"], base_channels=cfg["model"]["base_channels"]
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["learning_rate"], weight_decay=cfg["train"]["weight_decay"])
        trainer.fit(model, loaders, opt)
    elif args.phase == "dcgan":
        gen = Generator(latent_dim=cfg["model"]["latent_dim"], base_channels=cfg["model"]["base_channels"]).to(device)
        disc = Discriminator(base_channels=cfg["model"]["base_channels"]).to(device)
        opt_g = torch.optim.Adam(gen.parameters(), lr=cfg["train"]["learning_rate"], betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(disc.parameters(), lr=cfg["train"]["learning_rate"], betas=(0.5, 0.999))
        trainer.fit((gen, disc), loaders, (opt_g, opt_d))
    else:
        model = TelemetryAttentionModel(
            num_features=cfg["data"]["telemetry"]["num_features"],
            embed_dim=cfg["model"]["embed_dim"],
            num_heads=cfg["model"]["num_heads"],
            ff_dim=cfg["model"]["ff_dim"],
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["learning_rate"], weight_decay=cfg["train"]["weight_decay"])
        trainer.fit(model, loaders, opt)

    print(f"Training complete for phase={args.phase}")
    print(f"Artifacts: {Path(cfg['artifact_root']) / args.phase}")


if __name__ == "__main__":
    main()
