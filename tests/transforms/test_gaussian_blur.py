import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from lightly.transforms.gaussian_blur import GaussianBlur


class TestGaussianBlur:
    @pytest.mark.parametrize("w", [1, 10, 100])
    @pytest.mark.parametrize("h", [1, 10, 100])
    def test_on_pil_image(self, w: int, h: int) -> None:
        gaussian_blur = GaussianBlur(prob=1.0)
        sample = Image.new("RGB", (w, h))
        out = gaussian_blur(sample)
        assert isinstance(out, Image.Image)
        assert out.size == (w, h)

    @pytest.mark.parametrize("w", [1, 10, 100])
    @pytest.mark.parametrize("h", [1, 10, 100])
    def test_on_tensor(self, w: int, h: int) -> None:
        gaussian_blur = GaussianBlur(prob=1.0)
        sample_tensor = torch.randn(3, h, w)
        out = gaussian_blur(sample_tensor)
        assert isinstance(out, torch.Tensor)
        assert out.shape == sample_tensor.shape
        assert out.dtype == sample_tensor.dtype

    @pytest.mark.parametrize("w", [1, 10, 100])
    @pytest.mark.parametrize("h", [1, 10, 100])
    def test_on_uint8_tensor(self, w: int, h: int) -> None:
        gaussian_blur = GaussianBlur(prob=1.0)
        sample_tensor = torch.randint(0, 256, (3, h, w), dtype=torch.uint8)
        out = gaussian_blur(sample_tensor)
        assert isinstance(out, torch.Tensor)
        assert out.shape == sample_tensor.shape
        assert out.dtype == torch.uint8

    def test_prob_zero_returns_original_without_conversion(self) -> None:
        gaussian_blur = GaussianBlur(prob=0.0)
        sample_tensor = torch.randn(3, 16, 16)
        out = gaussian_blur(sample_tensor)
        assert out is sample_tensor

    def test_sigma_zero_returns_original(self) -> None:
        gaussian_blur = GaussianBlur(prob=1.0, sigmas=(0.0, 0.0))
        sample_tensor = torch.randn(3, 16, 16)
        out = gaussian_blur(sample_tensor)
        assert out is sample_tensor

    @pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
    def test_tensor_matches_pil(self, sigma: float) -> None:
        """Regression test for #1052: sigma must be the std of the Gaussian."""
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        blurred_pil = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(sigma))
        expected = torch.from_numpy(np.array(blurred_pil)).permute(2, 0, 1).float()

        sample = torch.from_numpy(arr).permute(2, 0, 1)
        out = GaussianBlur(prob=1.0, sigmas=(sigma, sigma))(sample)
        assert isinstance(out, torch.Tensor)
        assert (out.float() - expected).abs().mean() < 3.0

    @pytest.mark.parametrize("prob", [0.0, 1.0])
    def test_on_2d_grayscale_tensor(
        self, prob: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from torchvision.transforms import functional as F_v1

        import lightly.transforms.gaussian_blur as gaussian_blur_module

        sample = torch.rand(16, 16)
        out_default = GaussianBlur(prob=prob, sigmas=(1.0, 1.0))(sample)
        assert isinstance(out_default, torch.Tensor)
        assert out_default.shape == (1, 16, 16)

        # Also verify against legacy torchvision v1 functional backend.
        monkeypatch.setattr(gaussian_blur_module, "F", F_v1)
        out_v1 = GaussianBlur(prob=prob, sigmas=(1.0, 1.0))(sample)
        assert isinstance(out_v1, torch.Tensor)
        assert out_v1.shape == (1, 16, 16)

    def test_on_cpu_float16_tensor(self) -> None:
        sample = torch.rand(3, 16, 16, dtype=torch.float16)
        out = GaussianBlur(prob=1.0, sigmas=(1.0, 1.0))(sample)
        assert isinstance(out, torch.Tensor)
        assert out.shape == sample.shape
        assert out.dtype == torch.float16
        assert torch.isfinite(out).all()

    def test_init__keyword_only(self) -> None:
        with pytest.raises(TypeError):
            GaussianBlur(0.5)  # type: ignore[misc]
