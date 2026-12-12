from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid


def _to_numpy_img(t: torch.Tensor):
    t = (t.detach().cpu() * 0.5) + 0.5
    t = t.clamp(0, 1)
    return t.permute(1, 2, 0).numpy()


def save_reconstruction_grid(
    inputs: torch.Tensor,
    outputs: torch.Tensor,
    out_path: str | Path,
    max_items: int = 8,
) -> None:
    """Save a side-by-side grid comparing input and reconstructed images."""
    if inputs.size(0) == 0 or outputs.size(0) == 0:
        raise ValueError("Cannot save reconstruction grid from empty tensors.")
    n = min(max_items, inputs.size(0), outputs.size(0))
    top = make_grid(inputs[:n], nrow=n)
    bottom = make_grid(outputs[:n], nrow=n)
    fig, axes = plt.subplots(2, 1, figsize=(max(4, 2 * n), 4))
    axes[0].imshow(_to_numpy_img(top))
    axes[0].set_title("Input")
    axes[0].axis("off")
    axes[1].imshow(_to_numpy_img(bottom))
    axes[1].set_title("Reconstruction")
    axes[1].axis("off")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_generated_grid(samples: torch.Tensor, out_path: str | Path, nrow: int = 8) -> None:
    """Save a grid of generated sample images."""
    if samples.size(0) == 0:
        raise ValueError("Cannot save generated grid from empty tensor.")
    grid = make_grid(samples, nrow=nrow)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(_to_numpy_img(grid))
    ax.axis("off")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_attention_heatmap(attn_weights: torch.Tensor, out_path: str | Path) -> None:
    """Save a self-attention weight heatmap for the first sample in a batch."""
    if attn_weights.size(0) == 0:
        raise ValueError("Cannot save attention heatmap from empty tensor.")
    # MultiheadAttention returns either [B, T, T] or [B, H, T, T] depending on averaging.
    w = attn_weights.detach().cpu()
    if w.dim() == 4:
        w = w[0].mean(dim=0)
    else:
        w = w[0]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(w.numpy(), aspect="auto", cmap="viridis")
    ax.set_title("Attention Weights")
    ax.set_xlabel("Key timestep")
    ax.set_ylabel("Query timestep")
    fig.colorbar(im, ax=ax)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
