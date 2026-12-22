from __future__ import annotations

import pytest
import torch
from PIL import Image

from lightly.transforms.fda_transform import (
    FDATransform,
    FDAView1Transform,
    FDAView2Transform,
)

from .. import helpers


def test_view_on_pil_image() -> None:
    single_view_transform = FDAView1Transform(input_size=32)
    sample = Image.new("RGB", (100, 100))
    output = single_view_transform(sample)
    assert output.shape == (3, 32, 32)


def test_multi_view_on_pil_image() -> None:
    multi_view_transform = FDATransform(
        view_1_transform=FDAView1Transform(input_size=32),
        view_2_transform=FDAView2Transform(input_size=32),
    )
    sample = Image.new("RGB", (100, 100))
    output = helpers.assert_list_tensor(multi_view_transform(sample))
    assert len(output) == 2
    assert output[0].shape == (3, 32, 32)
    assert output[1].shape == (3, 32, 32)


@pytest.mark.parametrize("view_transform", [FDAView1Transform, FDAView2Transform])
def test_view_saturates_out_of_range_values(
    view_transform: type[FDAView1Transform] | type[FDAView2Transform],
) -> None:
    # Rescaling the amplitude by at least 1.2 pushes all pixels above 1. They must be
    # clipped to white instead of wrapping around to dark values.
    transform = view_transform(
        input_size=32,
        cj_prob=0.0,
        random_gray_scale=0.0,
        gaussian_blur=0.0,
        ampl_rescale_range=(1.2, 1.3),
        ampl_rescale_prob=1.0,
        phase_shift_prob=0.0,
        rand_freq_mask_prob=0.0,
        gmm_prob=0.0,
        normalize=None,
    )
    sample = Image.new("RGB", (100, 100), color=(240, 240, 240))
    output = transform(sample)
    assert torch.equal(output, torch.ones(3, 32, 32))
