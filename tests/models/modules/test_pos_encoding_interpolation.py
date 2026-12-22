from __future__ import annotations

import pytest
import torch

from lightly.utils import dependency

if not dependency.torchvision_vit_available():
    # We do not use pytest.importorskip on module level because it makes mypy unhappy.
    pytest.skip(
        "Torchvision vision transformer is not available", allow_module_level=True
    )

from torchvision.models import VisionTransformer

from lightly.models.modules.ijepa import IJEPAEncoder
from lightly.models.modules.masked_autoencoder import MAEEncoder
from lightly.models.modules.masked_vision_transformer_torchvision import (
    MaskedVisionTransformerTorchvision,
)


@pytest.mark.parametrize("grid, new_grid", [(14, 29), (14, 45), (37, 15), (37, 30)])
def test_interpolate_pos_encoding__encoders(grid: int, new_grid: int) -> None:
    for encoder_class in (MAEEncoder, IJEPAEncoder):
        encoder = encoder_class(
            seq_length=grid**2 + 1,
            num_layers=1,
            num_heads=2,
            hidden_dim=8,
            mlp_dim=8,
            dropout=0.0,
            attention_dropout=0.0,
        )
        tokens = torch.zeros(1, new_grid**2 + 1, 8)

        pos_embedding = encoder.interpolate_pos_encoding(tokens)

        assert pos_embedding.shape == tokens.shape


@pytest.mark.parametrize("grid, new_grid", [(14, 29), (14, 45), (37, 15), (37, 30)])
def test_interpolate_pos_encoding__torchvision(grid: int, new_grid: int) -> None:
    vit = VisionTransformer(
        image_size=grid * 2,
        patch_size=2,
        num_layers=1,
        num_heads=2,
        hidden_dim=8,
        mlp_dim=8,
    )
    model = MaskedVisionTransformerTorchvision(vit=vit)

    tokens = model.encode(torch.zeros(1, 3, new_grid * 2, new_grid * 2))

    assert tokens.shape == (1, new_grid**2 + 1, 8)
