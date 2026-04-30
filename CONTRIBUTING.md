# Contributing to Automotive ML Pipeline

Thank you for your interest in contributing! Here's how you can help:

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR-USERNAME/automotive-ml-pipeline.git`
3. Create a virtual environment: `python -m venv venv`
4. Activate it: `. venv/bin/activate` (Linux/Mac) or `venv\Scripts\activate` (Windows)
5. Install dev dependencies: `pip install -r requirements-dev.txt`

## Development Workflow

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Run tests: `pytest`
4. Format code: `black . && isort .`
5. Commit with clear messages: `git commit -m "Add feature description"`
6. Push to your fork: `git push origin feature/your-feature`
7. Create a Pull Request

## Code Style

- Use `black` for formatting
- Use `isort` for import sorting
- Follow PEP 8 guidelines
- Add type hints where possible

## Adding New Models

1. Create model file in `models/`
2. Inherit from `BaseModel` in `models/base.py`
3. Implement `encode()` and `decode()` methods
4. Add phase-specific config in `configs/`
5. Update training script to support new phase

## Testing

Run tests with: `pytest -v --cov=.`

## Issues & Discussions

- Report bugs in GitHub Issues
- Propose features with clear use cases
- Ask questions in Discussions

Thank you for contributing!
