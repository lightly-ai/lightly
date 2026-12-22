from __future__ import annotations

import pytest

from lightly.transforms.dino_transform import DINOTransform
from lightly.transforms.ibot_transform import IBOTTransform
from lightly.transforms.msn_transform import MSNTransform
from lightly.transforms.multi_view_transform import MultiViewTransform
from lightly.transforms.torchvision_v2_compatibility import torchvision_transforms as T


@pytest.mark.parametrize(
    "transform_class", [DINOTransform, IBOTTransform, MSNTransform]
)
def test_color_jitter_arguments_are_used_for_all_views(
    transform_class: type[MultiViewTransform],
) -> None:
    transform = transform_class(  # type: ignore[call-arg]
        cj_strength=0.25, cj_bright=0.4, cj_contrast=0.3, cj_sat=0.2, cj_hue=0.1
    )

    for view_transform in transform.transforms:
        (color_jitter,) = [
            t
            for random_apply in view_transform.transform.transforms  # type: ignore[attr-defined]
            if isinstance(random_apply, T.RandomApply)
            for t in random_apply.transforms
            if isinstance(t, T.ColorJitter)
        ]
        assert color_jitter.brightness == pytest.approx((0.9, 1.1))
        assert color_jitter.contrast == pytest.approx((0.925, 1.075))
        assert color_jitter.saturation == pytest.approx((0.95, 1.05))
        assert color_jitter.hue == pytest.approx((-0.025, 0.025))
