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
    with open(base_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(phase_path, "r", encoding="utf-8") as f:
        phase_cfg = yaml.safe_load(f)
    return _deep_merge(base_cfg, phase_cfg)
