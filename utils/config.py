from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(base_path: str | Path, phase_path: str | Path) -> Dict[str, Any]:
    """Load base and phase YAML configs and recursively merge them."""
    base_file = Path(base_path)
    phase_file = Path(phase_path)
    if not base_file.exists():
        raise FileNotFoundError(f"Base config not found: {base_file}")
    if not phase_file.exists():
        raise FileNotFoundError(f"Phase config not found: {phase_file}")

    with base_file.open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f) or {}
    with phase_file.open("r", encoding="utf-8") as f:
        phase_cfg = yaml.safe_load(f) or {}
    return _deep_merge(base_cfg, phase_cfg)
