from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.loaders import build_image_loaders, build_telemetry_loaders
from evaluation.metrics import binary_accuracy_from_logits, mae_metric, mse_metric
from evaluation.visualizations import save_attention_heatmap, save_generated_grid, save_reconstruction_grid
from models.ae import ConvAutoEncoder
from models.attention import TelemetryAttentionModel
from models.dcgan import Generator
from models.vae import ConvVAE
from utils.checkpoints import load_checkpoint
from utils.config import load_config
from utils.device import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate one project phase")
    parser.add_argument("--phase", choices=["ae", "vae", "dcgan", "attention"], required=True)
    parser.add_argument("--base", default="configs/base.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.base, f"configs/phase_{args.phase}.yaml")
    device = resolve_device(cfg.get("device", "cpu"))
    artifact_dir = Path(cfg["artifact_root"]) / args.phase
    ckpt_path = artifact_dir / "best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if args.phase in {"ae", "vae", "dcgan"}:
        loaders = build_image_loaders(cfg)
    else:
        loaders = build_telemetry_loaders(cfg)

    ckpt = load_checkpoint(ckpt_path, map_location=str(device))

    if args.phase == "ae":
        model = ConvAutoEncoder(cfg["model"]["latent_dim"], cfg["model"]["base_channels"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        x, _ = next(iter(loaders["test"]))
        x = x.to(device)
        with torch.no_grad():
            recon = model(x)
        print("MSE:", mse_metric(recon, x))
        save_reconstruction_grid(x, recon, artifact_dir / "reconstruction.png")

    elif args.phase == "vae":
        model = ConvVAE(cfg["model"]["latent_dim"], cfg["model"]["base_channels"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        x, _ = next(iter(loaders["test"]))
        x = x.to(device)
        with torch.no_grad():
            recon, _, _ = model(x)
        print("MSE:", mse_metric(recon, x))
        save_reconstruction_grid(x, recon, artifact_dir / "reconstruction.png")

    elif args.phase == "dcgan":
        gen = Generator(cfg["model"]["latent_dim"], cfg["model"]["base_channels"]).to(device)
        gen.load_state_dict(ckpt["generator"])
        gen.eval()
        with torch.no_grad():
            noise = torch.randn(64, cfg["model"]["latent_dim"], 1, 1, device=device)
            samples = gen(noise)
        save_generated_grid(samples, artifact_dir / "generated.png")
        print("Generated samples saved.")

    else:
        model = TelemetryAttentionModel(
            num_features=cfg["data"]["telemetry"]["num_features"],
            embed_dim=cfg["model"]["embed_dim"],
            num_heads=cfg["model"]["num_heads"],
            ff_dim=cfg["model"]["ff_dim"],
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        x, y_temp, y_anom = next(iter(loaders["test"]))
        x = x.to(device)
        y_temp = y_temp.to(device)
        y_anom = y_anom.to(device)
        with torch.no_grad():
            pred_temp, pred_logit, attn = model(x)
        print("Temp MSE:", mse_metric(pred_temp, y_temp))
        print("Temp MAE:", mae_metric(pred_temp, y_temp))
        print("Anomaly accuracy:", binary_accuracy_from_logits(pred_logit, y_anom))
        save_attention_heatmap(attn, artifact_dir / "attention_heatmap.png")


if __name__ == "__main__":
    main()
