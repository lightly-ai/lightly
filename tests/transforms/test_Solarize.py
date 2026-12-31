import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from lightly.transforms.solarize import RandomSolarization


class TestRandomSolarization:
    @pytest.mark.parametrize("w", [32, 64, 128])
    @pytest.mark.parametrize("h", [32, 64, 128])
    def test_on_pil_image(self, w: int, h: int) -> None:
        solarization = RandomSolarization(0.5)
        sample = Image.new("RGB", (w, h))
        out = solarization(sample)
        assert isinstance(out, Image.Image)
        assert out.size == (w, h)

    @pytest.mark.parametrize("threshold", [1, 128, 255])
    def test_tensor_matches_pil(self, threshold: int) -> None:
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        solarized = ImageOps.solarize(Image.fromarray(arr), threshold=threshold)
        expected = torch.from_numpy(np.array(solarized)).permute(2, 0, 1) / 255.0

        sample = torch.from_numpy(arr).permute(2, 0, 1) / 255.0
        out = RandomSolarization(prob=1.0, threshold=threshold)(sample)
        assert isinstance(out, torch.Tensor)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_on_uint8_tensor(self) -> None:
        sample = torch.tensor([[[0, 127, 128, 255]]], dtype=torch.uint8)
        out = RandomSolarization(prob=1.0, threshold=128)(sample)
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.uint8
        assert torch.equal(out, torch.tensor([[[0, 127, 127, 0]]], dtype=torch.uint8))

    def test_on_float_tensor_with_int_threshold(self) -> None:
        sample = torch.tensor(
            [[[0.0, 127.0 / 255.0, 128.0 / 255.0, 1.0]]], dtype=torch.float32
        )
        out = RandomSolarization(prob=1.0, threshold=128)(sample)
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32
        expected = torch.tensor([[[0.0, 127.0 / 255.0, 1.0 - 128.0 / 255.0, 0.0]]])
        assert torch.allclose(out, expected)

    def test_prob_zero_returns_original(self) -> None:
        sample = torch.rand(3, 16, 16)
        out = RandomSolarization(prob=0.0)(sample)
        assert out is sample
