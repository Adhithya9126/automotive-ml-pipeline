from __future__ import annotations

import pytest

from utils.config import load_config


@pytest.mark.parametrize("phase", ["ae", "vae", "dcgan", "attention"])
def test_load_phase_configs(phase: str) -> None:
    cfg = load_config("configs/base.yaml", f"configs/phase_{phase}.yaml")
    assert cfg["phase"] == phase
    assert "train" in cfg
    assert "data" in cfg
    assert "model" in cfg


def test_load_config_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml", "configs/phase_ae.yaml")
