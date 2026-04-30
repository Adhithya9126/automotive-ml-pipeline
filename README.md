# Automotive Multi-Stage Deep Learning Pipeline

A modular PyTorch implementation of four foundational AI architectures for automotive applications.

## Overview

This project implements four complementary deep learning models:

1. **Autoencoder (AE)** — Learns compressed representations and reconstructs automotive images
2. **Variational Autoencoder (VAE)** — Samples from learned latent space for image generation and interpolation
3. **DCGAN** — Generates high-quality synthetic automotive images via adversarial training
4. **Self-Attention Model** — Forecasts telemetry sequences and detects anomalies using attention mechanisms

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

# For development: pip install -r requirements-dev.txt
```

## Quick Start

```bash
# Download data (optional)
python scripts/download_data.py

# Train Autoencoder
python scripts/train_phase.py --phase ae

# Evaluate trained model
python scripts/evaluate.py --phase ae
```

## Training

Train any phase independently:

```bash
python scripts/train_phase.py --phase ae         # Autoencoder
python scripts/train_phase.py --phase vae        # Variational Autoencoder
python scripts/train_phase.py --phase dcgan      # DCGAN
python scripts/train_phase.py --phase attention  # Self-Attention
```

## Evaluation

Generate metrics and visualizations for any trained model:

```bash
python scripts/evaluate.py --phase ae         # Reconstruction grid
python scripts/evaluate.py --phase vae        # Generated samples
python scripts/evaluate.py --phase dcgan      # Sample grid
python scripts/evaluate.py --phase attention  # Attention heatmap
```

## Project Structure

```
.
├── configs/              # YAML configuration files (base + phase-specific)
├── data/                 # Data loading and preprocessing
├── models/               # Model implementations
├── scripts/              # Training and evaluation scripts
├── training/             # Loss functions and trainer
├── evaluation/           # Metrics and visualization utilities
├── utils/                # Device, config, checkpoint management
├── artifacts/            # Pre-trained checkpoints and results
└── notebooks/            # Jupyter notebooks for exploration
```

## Configuration

- **Base config**: `configs/base.yaml` — CPU/GPU settings, default hyperparameters
- **Phase configs**: `configs/phase_*.yaml` — Model-specific settings

Edit configs to customize:
- Learning rates and batch sizes
- Model architectures (latent dimensions, channels)
- Training epochs and early stopping
- Device (CPU/GPU)

## Features

✅ Pre-trained model checkpoints included  
✅ CPU-first, GPU-ready defaults  
✅ Auto-fallback to synthetic data if real data unavailable  
✅ Modular, extensible architecture  
✅ Comprehensive evaluation metrics and visualizations  

## Notes

- CPU-first defaults configured in `configs/base.yaml`
- Image phases auto-fallback to synthetic images if no files in `data/raw/cars`
- Telemetry phase uses synthetic sequence generation by default
- All pre-trained models available in `artifacts/*/best.pt`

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
