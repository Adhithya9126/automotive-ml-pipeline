from __future__ import annotations

import pytest
import torch

from models.ae import ConvAutoEncoder
from models.attention import TelemetryAttentionModel
from models.dcgan import Discriminator, Generator
from models.vae import ConvVAE


@pytest.mark.parametrize("image_size", [32, 64])
def test_autoencoder_shapes(image_size: int) -> None:
    model = ConvAutoEncoder(latent_dim=16, base_channels=8, image_size=image_size)
    x = torch.randn(4, 3, image_size, image_size)
    z = model.encode(x)
    recon = model(x)
    assert z.shape == (4, 16)
    assert recon.shape == x.shape


@pytest.mark.parametrize("image_size", [32, 64])
def test_vae_shapes(image_size: int) -> None:
    model = ConvVAE(latent_dim=16, base_channels=8, image_size=image_size)
    x = torch.randn(4, 3, image_size, image_size)
    recon, mu, logvar = model(x)
    assert recon.shape == x.shape
    assert mu.shape == (4, 16)
    assert logvar.shape == (4, 16)


def test_dcgan_shapes() -> None:
    gen = Generator(latent_dim=32, base_channels=16)
    disc = Discriminator(base_channels=16)
    z = torch.randn(4, 32, 1, 1)
    fake = gen(z)
    scores = disc(fake)
    assert fake.shape == (4, 3, 64, 64)
    assert scores.shape == (4,)
    assert torch.all((scores >= 0.0) & (scores <= 1.0))


def test_attention_model_shapes() -> None:
    model = TelemetryAttentionModel(num_features=8, embed_dim=32, num_heads=4, ff_dim=64)
    x = torch.randn(4, 20, 8)
    temp_pred, anom_logit, attn = model(x)
    assert temp_pred.shape == (4,)
    assert anom_logit.shape == (4,)
    assert attn.shape == (4, 20, 20)


def test_invalid_model_dims_raise() -> None:
    with pytest.raises(ValueError):
        ConvAutoEncoder(image_size=30)
    with pytest.raises(ValueError):
        TelemetryAttentionModel(num_features=8, embed_dim=30, num_heads=4)
