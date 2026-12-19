from typing import List

from PIL import Image
from torch import Tensor

from lightly.transforms.vicregl_transform import VICRegLTransform, VICRegLViewTransform

from .. import helpers


def test_view_on_pil_image() -> None:
    single_view_transform = VICRegLViewTransform()
    sample = Image.new("RGB", (100, 100))
    output = single_view_transform(sample)
    assert output.shape == (3, 100, 100)


def test_multi_view_on_pil_image() -> None:
    multi_view_transform = VICRegLTransform(
        global_crop_size=32,
        local_crop_size=8,
        n_local_views=6,
        global_grid_size=4,
        local_grid_size=2,
    )
    sample = Image.new("RGB", (100, 100))
    output = helpers.assert_list_tensor(multi_view_transform(sample))
    assert len(output) == 16  # (2 global crops * 2) + (6 local crops * 2)
    global_views = output[:2]
    local_views = output[2:8]
    global_grids = output[8:10]
    local_grids = output[10:]
    assert all(view.shape == (3, 32, 32) for view in global_views)
    assert all(view.shape == (3, 8, 8) for view in local_views)
    assert all(grid.shape == (4, 4, 2) for grid in global_grids)
    assert all(grid.shape == (2, 2, 2) for grid in local_grids)


def test_local_transform_forwards_vf_prob_and_color_jitter_args() -> None:
    # Default vf_prob=0.0 must apply to both global and local views (not fall back to 0.5)
    default_transform = VICRegLTransform(n_global_views=1, n_local_views=1)
    global_crop, _ = default_transform.transforms[0]
    local_crop, _ = default_transform.transforms[1]
    assert global_crop.vf_prob == 0.0
    assert local_crop.vf_prob == 0.0
    assert local_crop.vertical_flip.p == 0.0

    # Custom vf_prob and color jitter args must be forwarded to local views as well
    custom_transform = VICRegLTransform(
        n_global_views=1,
        n_local_views=1,
        vf_prob=0.25,
        cj_strength=1.0,
        cj_bright=0.3,
        cj_contrast=0.4,
        cj_sat=0.2,
        cj_hue=0.1,
    )
    _, global_view = custom_transform.transforms[0]
    local_crop_custom, local_view = custom_transform.transforms[1]
    assert local_crop_custom.vf_prob == 0.25
    assert local_crop_custom.vertical_flip.p == 0.25
    global_cj = global_view.transform.transforms[0].transforms[0]
    local_cj = local_view.transform.transforms[0].transforms[0]
    assert local_cj.brightness == global_cj.brightness
    assert local_cj.contrast == global_cj.contrast
    assert local_cj.saturation == global_cj.saturation
    assert local_cj.hue == global_cj.hue
