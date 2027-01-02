from __future__ import annotations

import pytest
from PIL import Image

from lightly.transforms.pirl_transform import PIRLTransform

from .. import helpers


def test_multi_view_on_pil_image() -> None:
    multi_view_transform = PIRLTransform(input_size=32)
    sample = Image.new("RGB", (100, 100))
    output = helpers.assert_list_tensor(multi_view_transform(sample))
    assert len(output) == 2
    assert output[0].shape == (3, 32, 32)
    assert output[1].shape == (9, 3, 10, 10)


@pytest.mark.parametrize("image_size", [(256, 256), (48, 48), (500, 40)])
def test_jigsaw_view__is_resized_crop_of_image(image_size: tuple[int, int]) -> None:
    multi_view_transform = PIRLTransform(
        input_size=64,
        min_scale=1.0,
        cj_prob=0.0,
        random_gray_scale=0.0,
        normalize=None,
    )
    # White image with a black top-left corner.
    sample = Image.new("RGB", image_size, color=(255, 255, 255))
    sample.paste((0, 0, 0), (0, 0, image_size[0] // 4, image_size[1] // 4))

    patches = helpers.assert_list_tensor(multi_view_transform(sample))[1]

    assert patches.shape == (9, 3, 21, 21)
    assert patches.mean() > 0.8
