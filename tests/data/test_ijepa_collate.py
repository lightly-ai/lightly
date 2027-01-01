from __future__ import annotations

import pytest
import torch

from lightly.data.ijepa_collate import IJEPAMaskCollator

# IJEPAMaskCollator calls torch.utils.data.default_collate, which was added in
# torch 1.11. The minimal dependency set pins an older version.
DEFAULT_COLLATE_AVAILABLE = hasattr(torch.utils.data, "default_collate")
requires_default_collate = pytest.mark.skipif(
    not DEFAULT_COLLATE_AVAILABLE,
    reason="torch.utils.data.default_collate requires torch>=1.11",
)


def test_init__int_input_size() -> None:
    collator = IJEPAMaskCollator(input_size=224, patch_size=32)
    assert (collator.height, collator.width) == (7, 7)


def test_step__increments() -> None:
    collator = IJEPAMaskCollator()
    assert collator.step() == 0
    assert collator.step() == 1


@requires_default_collate
def test_call() -> None:
    batch_size, npred, nenc = 4, 2, 1
    collator = IJEPAMaskCollator(
        input_size=(224, 224), patch_size=32, npred=npred, nenc=nenc
    )
    batch = [(torch.rand(3, 224, 224), 0) for _ in range(batch_size)]

    collated_batch, masks_enc, masks_pred = collator(batch)

    images, labels = collated_batch
    assert images.shape == (batch_size, 3, 224, 224)
    assert labels.shape == (batch_size,)

    assert len(masks_enc) == nenc
    assert len(masks_pred) == npred
    for mask in list(masks_enc) + list(masks_pred):
        # One mask per image, all truncated to the same number of patches.
        assert mask.shape[0] == batch_size
        assert mask.dtype == torch.int64


@requires_default_collate
def test_call__allow_overlap() -> None:
    collator = IJEPAMaskCollator(
        input_size=(224, 224), patch_size=32, allow_overlap=True
    )
    batch = [(torch.rand(3, 224, 224), 0) for _ in range(2)]

    _, masks_enc, masks_pred = collator(batch)

    assert len(masks_enc) == 1
    assert len(masks_pred) == 2


def test_collate_module__removed() -> None:
    with pytest.raises(ImportError):
        import lightly.data.collate  # noqa: F401


def test_sample_block_mask__covers_every_patch() -> None:
    # Blocks can be placed anywhere, including against the last row and column.
    torch.manual_seed(0)
    collator = IJEPAMaskCollator(input_size=64, patch_size=16, min_keep=1)
    covered = torch.zeros(collator.height * collator.width, dtype=torch.bool)
    for _ in range(200):
        mask, _ = collator._sample_block_mask(b_size=(2, 2))
        covered[mask] = True
    assert covered.all()


@pytest.mark.parametrize("b_size", [(1, 3), (2, 2)])
def test_sample_block_mask__block_within_min_keep(b_size: tuple[int, int]) -> None:
    # A block of at most min_keep patches can never give a valid mask. Sampling
    # used to retry forever.
    collator = IJEPAMaskCollator(input_size=64, patch_size=16, min_keep=4)
    with pytest.raises(ValueError, match="min_keep=4"):
        collator._sample_block_mask(b_size=b_size)


def test_sample_block_mask__block_above_min_keep() -> None:
    collator = IJEPAMaskCollator(input_size=64, patch_size=16, min_keep=4)
    mask, mask_complement = collator._sample_block_mask(b_size=(2, 3))
    assert mask.numel() == 6
    assert mask_complement.sum() == collator.height * collator.width - 6


def test_sample_block_mask__single_patch() -> None:
    # The acceptable region leaves one patch of the block.
    collator = IJEPAMaskCollator(input_size=48, patch_size=16, min_keep=0)
    region = torch.zeros((3, 3), dtype=torch.int32)
    region[1, 1] = 1
    mask, _ = collator._sample_block_mask(b_size=(2, 2), acceptable_regions=[region])
    assert mask.tolist() == [4]
