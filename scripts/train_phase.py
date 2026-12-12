from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from data.loaders import build_image_loaders, build_telemetry_loaders  # noqa: E402
from models.ae import ConvAutoEncoder  # noqa: E402
from models.attention import TelemetryAttentionModel  # noqa: E402
from models.dcgan import Discriminator, Generator  # noqa: E402
from models.vae import ConvVAE  # noqa: E402
from training.trainer import Trainer  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.device import resolve_device, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one project phase")
    parser.add_argument("--phase", choices=["ae", "vae", "dcgan", "attention"], required=True)
    parser.add_argument("--base", default="configs/base.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None, help="Override device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase_cfg = f"configs/phase_{args.phase}.yaml"
    cfg = load_config(args.base, phase_cfg)

    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["learning_rate"] = args.lr
    if args.device is not None:
        cfg["device"] = args.device

    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "cpu"))
    trainer = Trainer(cfg=cfg, device=device)

    if args.phase in {"ae", "vae", "dcgan"}:
        loaders = build_image_loaders(cfg)
    else:
        loaders = build_telemetry_loaders(cfg)

    image_size = cfg["data"]["image"]["image_size"]
    lr = cfg["train"]["learning_rate"]
    weight_decay = cfg["train"]["weight_decay"]

    if args.phase == "ae":
        model = ConvAutoEncoder(
            latent_dim=cfg["model"]["latent_dim"],
            base_channels=cfg["model"]["base_channels"],
            image_size=image_size,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        best_val = trainer.fit(model, loaders, opt)
    elif args.phase == "vae":
        model = ConvVAE(
            latent_dim=cfg["model"]["latent_dim"],
            base_channels=cfg["model"]["base_channels"],
            image_size=image_size,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        best_val = trainer.fit(model, loaders, opt)
    elif args.phase == "dcgan":
        gen = Generator(
            latent_dim=cfg["model"]["latent_dim"],
            base_channels=cfg["model"]["base_channels"],
        ).to(device)
        disc = Discriminator(base_channels=cfg["model"]["base_channels"]).to(device)
        opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
        best_val = trainer.fit((gen, disc), loaders, (opt_g, opt_d))
    else:
        model = TelemetryAttentionModel(
            num_features=cfg["data"]["telemetry"]["num_features"],
            embed_dim=cfg["model"]["embed_dim"],
            num_heads=cfg["model"]["num_heads"],
            ff_dim=cfg["model"]["ff_dim"],
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        best_val = trainer.fit(model, loaders, opt)

    print(f"Training complete for phase={args.phase} (best_loss={best_val:.4f})")
    print(f"Artifacts: {Path(cfg['artifact_root']) / args.phase}")


if __name__ == "__main__":
    main()
