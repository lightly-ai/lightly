import pytest
import torch
from torch import nn

from lightly.utils import dependency

if not dependency.torchvision_vit_available():
    # We do not use pytest.importorskip on module level because it makes mypy unhappy.
    pytest.skip(
        "Torchvision vision transformer is not available", allow_module_level=True
    )


from torchvision.models import VisionTransformer

from lightly.data import IJEPAMaskCollator
from lightly.models import utils
from lightly.models.modules.ijepa import IJEPABackbone, IJEPAPredictor


def _vit(hidden_dim: int = 32) -> VisionTransformer:
    return VisionTransformer(
        image_size=64,
        patch_size=16,
        num_layers=1,
        num_heads=2,
        hidden_dim=hidden_dim,
        mlp_dim=64,
    )


class TestIJEPABackbone:
    def test_mask_indices_select_patches(self) -> None:
        # IJEPAMaskCollator returns patch indices in [0, num_patches), so index k
        # must select patch k, and the class token must never be selected.
        torch.manual_seed(0)
        backbone = IJEPABackbone.from_vit(_vit()).eval()
        # Identity transformer, so the encoder output shows which token went in.
        backbone.encoder.layers = nn.Identity()  # type: ignore[assignment]
        backbone.encoder.ln = nn.Identity()  # type: ignore[assignment]
        images = torch.randn(2, 3, 64, 64)
        patches = (
            backbone.images_to_tokens(images, prepend_class_token=False)
            + backbone.encoder.pos_embedding[:, 1:]
        )
        num_patches = patches.shape[1]

        assert backbone(images).shape == (2, num_patches, 32)
        torch.testing.assert_close(backbone(images), patches)

        idx_keep = torch.tensor([[0, 5, num_patches - 1], [3, 2, 1]])
        torch.testing.assert_close(
            backbone(images, idx_keep), utils.apply_masks(patches, idx_keep)
        )

    def test_forward_with_collator_masks(self) -> None:
        # Context encoder, predictor and target path of examples/pytorch/ijepa.py on
        # masks from the collator, with two context masks per image.
        torch.manual_seed(0)
        collator = IJEPAMaskCollator(input_size=64, patch_size=16, nenc=2)
        _, masks_enc, masks_pred = collator([(torch.zeros(1), 0)] * 2)
        encoder = IJEPABackbone.from_vit(_vit(hidden_dim=768))
        predictor = IJEPAPredictor.from_vit_encoder(
            _vit(hidden_dim=768).encoder, num_patches=16
        )
        images = torch.randn(2, 3, 64, 64)

        context = encoder(images, masks_enc)
        assert context.shape == (2 * 2, masks_enc[0].shape[1], 768)
        prediction = predictor(context, masks_enc, masks_pred)

        target = utils.apply_masks(encoder(images), masks_pred)
        target = utils.repeat_interleave_batch(target, 2, repeat=len(masks_enc))
        assert prediction.shape == target.shape
