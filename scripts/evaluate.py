from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.loaders import build_image_loaders, build_telemetry_loaders  # noqa: E402
from evaluation.metrics import binary_accuracy_from_logits, mae_metric, mse_metric  # noqa: E402
from evaluation.visualizations import (  # noqa: E402
    save_attention_heatmap,
    save_generated_grid,
    save_reconstruction_grid,
)
from models.ae import ConvAutoEncoder  # noqa: E402
from models.attention import TelemetryAttentionModel  # noqa: E402
from models.dcgan import Generator  # noqa: E402
from models.vae import ConvVAE  # noqa: E402
from utils.checkpoints import load_checkpoint  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.device import resolve_device, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one project phase")
    parser.add_argument("--phase", choices=["ae", "vae", "dcgan", "attention"], required=True)
    parser.add_argument("--base", default="configs/base.yaml")
    return parser.parse_args()


def _select_eval_loader(loaders: Dict[str, DataLoader]) -> Tuple[str, DataLoader]:
    """Pick test loader if non-empty, otherwise fall back to val or train."""
    for split in ("test", "val", "train"):
        loader = loaders.get(split)
        if loader is not None and len(loader) > 0:
            if split != "test":
                print(
                    f"Warning: 'test' split is empty; falling back to '{split}' split for evaluation."
                )
            return split, loader
    raise RuntimeError("All dataset splits are empty; cannot evaluate.")


def _save_eval_summary(artifact_dir: Path, summary: Dict) -> None:
    out_file = artifact_dir / "eval_metrics.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.base, f"configs/phase_{args.phase}.yaml")
    set_seed(cfg["seed"])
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
    image_size = cfg["data"]["image"]["image_size"]

    if args.phase in {"ae", "vae"}:
        split_name, eval_loader = _select_eval_loader(loaders)
        if args.phase == "ae":
            model = ConvAutoEncoder(
                cfg["model"]["latent_dim"], cfg["model"]["base_channels"], image_size=image_size
            ).to(device)
        else:
            model = ConvVAE(
                cfg["model"]["latent_dim"], cfg["model"]["base_channels"], image_size=image_size
            ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        total_mse = 0.0
        total_samples = 0
        vis_inputs = None
        vis_outputs = None

        with torch.no_grad():
            for x, _ in eval_loader:
                x = x.to(device)
                recon = model(x) if args.phase == "ae" else model(x)[0]
                if vis_inputs is None:
                    vis_inputs, vis_outputs = x, recon
                bsz = x.size(0)
                total_mse += mse_metric(recon, x) * bsz
                total_samples += bsz

        avg_mse = total_mse / max(1, total_samples)
        print(f"Split: {split_name} ({total_samples} samples)")
        print("MSE:", avg_mse)
        save_reconstruction_grid(vis_inputs, vis_outputs, artifact_dir / "reconstruction.png")
        _save_eval_summary(
            artifact_dir,
            {"phase": args.phase, "split": split_name, "samples": total_samples, "mse": avg_mse},
        )

    elif args.phase == "dcgan":
        gen = Generator(cfg["model"]["latent_dim"], cfg["model"]["base_channels"]).to(device)
        gen.load_state_dict(ckpt["generator"])
        gen.eval()
        with torch.no_grad():
            noise = torch.randn(64, cfg["model"]["latent_dim"], 1, 1, device=device)
            samples = gen(noise)
        save_generated_grid(samples, artifact_dir / "generated.png")
        _save_eval_summary(
            artifact_dir,
            {"phase": args.phase, "samples_generated": int(samples.size(0))},
        )
        print("Generated samples saved.")

    else:
        split_name, eval_loader = _select_eval_loader(loaders)
        model = TelemetryAttentionModel(
            num_features=cfg["data"]["telemetry"]["num_features"],
            embed_dim=cfg["model"]["embed_dim"],
            num_heads=cfg["model"]["num_heads"],
            ff_dim=cfg["model"]["ff_dim"],
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        total_mse = 0.0
        total_mae = 0.0
        total_acc = 0.0
        total_samples = 0
        vis_attn = None

        with torch.no_grad():
            for x, y_temp, y_anom in eval_loader:
                x = x.to(device)
                y_temp = y_temp.to(device)
                y_anom = y_anom.to(device)
                pred_temp, pred_logit, attn = model(x)
                if vis_attn is None:
                    vis_attn = attn
                bsz = x.size(0)
                total_mse += mse_metric(pred_temp, y_temp) * bsz
                total_mae += mae_metric(pred_temp, y_temp) * bsz
                total_acc += binary_accuracy_from_logits(pred_logit, y_anom) * bsz
                total_samples += bsz

        avg_mse = total_mse / max(1, total_samples)
        avg_mae = total_mae / max(1, total_samples)
        avg_acc = total_acc / max(1, total_samples)
        print(f"Split: {split_name} ({total_samples} samples)")
        print("Temp MSE:", avg_mse)
        print("Temp MAE:", avg_mae)
        print("Anomaly accuracy:", avg_acc)
        save_attention_heatmap(vis_attn, artifact_dir / "attention_heatmap.png")
        _save_eval_summary(
            artifact_dir,
            {
                "phase": args.phase,
                "split": split_name,
                "samples": total_samples,
                "temp_mse": avg_mse,
                "temp_mae": avg_mae,
                "anomaly_accuracy": avg_acc,
            },
        )


if __name__ == "__main__":
    main()
