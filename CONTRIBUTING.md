# Contributing to Automotive ML Pipeline

Thank you for your interest in contributing! Here's how you can help:

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR-USERNAME/automotive-ml-pipeline.git`
3. Create a virtual environment: `python -m venv venv`
4. Activate it: `. venv/bin/activate` (Linux/Mac) or `venv\Scripts\activate` (Windows)
5. Install dev dependencies: `pip install -r requirements-dev.txt`
6. Install the package in editable mode: `pip install -e .`

## Development Workflow

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Run tests and linter: `pytest && flake8 .`
4. Format code: `black . && isort .`
5. Commit with clear messages: `git commit -m "Add feature description"`
6. Push to your fork: `git push origin feature/your-feature`
7. Create a Pull Request

## Code Style

- Use `black` for formatting (line length 100)
- Use `isort` for import sorting
- Follow PEP 8 / `flake8` guidelines
- Add type hints and docstrings to new modules, classes, and functions

## Adding New Models

1. Create model file in `models/`
2. Inherit from `BaseModel` in `models/base.py` for encoder-decoder models (implementing `encode()` and `decode()`)
3. Add phase-specific config in `configs/`
4. Update `scripts/train_phase.py` and `scripts/evaluate.py` to support the new phase
5. Add unit and smoke tests under `tests/`

## Testing

Run tests with:

```bash
pytest
```

With coverage:

```bash
pytest --cov=.
```

## Issues & Discussions

- Report bugs in GitHub Issues
- Propose features with clear use cases
- Ask questions in Discussions

Thank you for contributing!
