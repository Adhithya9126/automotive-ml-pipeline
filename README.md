# Automotive Multi-Stage Deep Learning Pipeline

This project implements four foundational AI architectures in PyTorch:

1. Autoencoder (AE) for compression and reconstruction.
2. Variational Autoencoder (VAE) for latent interpolation and concept generation.
3. DCGAN for sharper image synthesis.
4. Self-Attention model for telemetry forecasting + anomaly detection.

## Quick Start

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/train_phase.py --phase ae
python scripts/evaluate.py --phase ae
```

## Train Any Phase

```bash
python scripts/train_phase.py --phase ae
python scripts/train_phase.py --phase vae
python scripts/train_phase.py --phase dcgan
python scripts/train_phase.py --phase attention
```

## Evaluate Any Phase

```bash
python scripts/evaluate.py --phase ae
python scripts/evaluate.py --phase vae
python scripts/evaluate.py --phase dcgan
python scripts/evaluate.py --phase attention
```

## Notes

- CPU-first defaults are configured in `configs/base.yaml`.
- Image phases auto-fallback to synthetic images if no files exist in `data/raw/cars`.
- Telemetry phase uses synthetic sequence generation by default.
