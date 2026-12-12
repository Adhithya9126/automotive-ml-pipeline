# Automotive Multi-Stage Deep Learning Pipeline

A modular PyTorch implementation of four foundational AI architectures for automotive applications.

## Overview

This project implements four complementary deep learning models:

1. **Autoencoder (AE)** — Learns compressed representations and reconstructs automotive images
2. **Variational Autoencoder (VAE)** — Samples from learned latent space for image generation and interpolation
3. **DCGAN** — Generates synthetic automotive images via adversarial training
4. **Self-Attention Model** — Forecasts engine coolant temperature and detects thermal anomalies from telemetry sequences

## Installation

### Prerequisites
- Python 3.9+
- pip or conda

### Setup

```bash
# Clone the repository
git clone https://github.com/Adhithya9126/automotive-ml-pipeline.git
cd automotive-ml-pipeline

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For development (tests, linting, notebooks):
# pip install -r requirements-dev.txt

# Install editable package so local imports resolve cleanly
pip install -e .
```

## Quick Start

```bash
# Prepare raw data directories (optional)
python scripts/download_data.py

# Train Autoencoder
python scripts/train_phase.py --phase ae

# Evaluate trained model
python scripts/evaluate.py --phase ae
```

## Interactive Dashboard

Run the Streamlit dashboard to upload image or telemetry CSV inputs, launch training/evaluation, inspect loss curves, and view generated artifacts:

```bash
streamlit run scripts/dashboard.py
```

The sidebar lets you choose a phase, upload car images (saved to `data/raw/cars`) or telemetry CSVs (saved to `data/raw/telemetry.csv`), run training or evaluation, and inspect outputs saved under `artifacts/<phase>/`.

## Training

Train any phase independently:

```bash
python scripts/train_phase.py --phase ae         # Autoencoder
python scripts/train_phase.py --phase vae        # Variational Autoencoder
python scripts/train_phase.py --phase dcgan      # DCGAN
python scripts/train_phase.py --phase attention  # Self-Attention
```

You can also override hyperparameters directly from the CLI without editing YAML files:

```bash
python scripts/train_phase.py --phase ae --epochs 5 --batch-size 16 --lr 0.0005 --device cpu
```

## Evaluation

Generate metrics (`eval_metrics.json`) and visualizations for any trained model:

```bash
python scripts/evaluate.py --phase ae         # Reconstruction grid + MSE
python scripts/evaluate.py --phase vae        # Reconstruction grid + MSE
python scripts/evaluate.py --phase dcgan      # 8x8 generated sample grid
python scripts/evaluate.py --phase attention  # Attention heatmap + temp MSE/MAE + anomaly accuracy
```

## Testing

Run the full unit and integration test suite:

```bash
pytest
```

## Project Structure

```text
.
├── .github/workflows/    # GitHub Actions CI workflow
├── configs/              # YAML configuration files (base + phase-specific)
├── data/                 # Data loading, CSV ingestion, and preprocessing
├── models/               # AE, VAE, DCGAN, and Attention model implementations
├── training/             # Loss functions and unified Trainer
├── evaluation/           # Evaluation metrics and matplotlib visualizations
├── utils/                # Device, config merging, checkpointing, and CSV logging
├── scripts/              # CLI training/evaluation scripts & Streamlit dashboard
├── tests/                # Pytest unit and integration test suite
├── artifacts/            # Pre-trained checkpoints, metrics, and evaluation outputs
├── notebooks/            # Exploratory Jupyter notebooks per phase
└── reports/              # Project report template
```

## Configuration

- **Base config**: `configs/base.yaml` — CPU/GPU settings, dataset paths, and default hyperparameters
- **Phase configs**: `configs/phase_*.yaml` — Model-specific settings

Edit configs to customize:
- Learning rates, batch sizes, and gradient clipping
- Model architectures (latent dimensions, channels, attention heads)
- Training epochs and loss weights
- Real data paths (`data.image.root_dir`, `data.telemetry.csv_path`)

## Features

- Pre-trained model checkpoints included under `artifacts/*/best.pt`
- CPU-first, GPU-ready defaults (`device: cpu` with automatic CUDA fallback)
- Auto-fallback to deterministic synthetic images and realistic synthetic telemetry if real data is unavailable
- Real telemetry CSV ingestion (`data/raw/telemetry.csv` or `data.telemetry.csv_path`)
- Interactive Streamlit dashboard for training, evaluation, and artifact inspection
- Automated test suite and GitHub Actions CI

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on development setup and contribution workflow.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Citation

If you use this project in research, please cite:

```bibtex
@software{automotive_ml_pipeline_2026,
  title={Automotive Multi-Stage Deep Learning Pipeline},
  author={Adhithya},
  year={2026},
  url={https://github.com/Adhithya9126/automotive-ml-pipeline}
}
```
