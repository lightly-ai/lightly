import unittest

import pytest
import torch
import torch.nn.functional as F
from pytest_mock import MockerFixture
from torch import Tensor
from torch import distributed as dist

from lightly.loss import VICRegLoss
from lightly.loss.vicreg_loss import covariance_loss


class TestVICRegLoss:
    def test__gather_distributed(self, mocker: MockerFixture) -> None:
        mock_is_available = mocker.patch.object(dist, "is_available", return_value=True)
        VICRegLoss(gather_distributed=True)
        mock_is_available.assert_called_once()

    def test__gather_distributed_dist_not_available(
        self, mocker: MockerFixture
    ) -> None:
        mock_is_available = mocker.patch.object(
            dist, "is_available", return_value=False
        )
        with pytest.raises(ValueError):
            VICRegLoss(gather_distributed=True)
        mock_is_available.assert_called_once()

    @pytest.mark.skipif(
        tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 3),
        reason="CPU float16 autocast requires PyTorch 2.3 or newer.",
    )
    @pytest.mark.parametrize(
        ("input_dtype", "autocast_dtype"),
        [
            (torch.float32, torch.float16),
            (torch.float16, torch.float16),
            (torch.bfloat16, torch.bfloat16),
        ],
    )
    def test_forward__autocast_covariance(
        self, input_dtype: torch.dtype, autocast_dtype: torch.dtype
    ) -> None:
        """Check the covariance penalty and its gradient against float32."""
        # Each unnormalized cross-product is 1024 * 8**2 = 65536, just above
        # the float16 range. The other two loss terms are zero for these views.
        x = torch.tensor([[8.0, 8.0], [-8.0, -8.0]]).repeat(512, 1).requires_grad_()
        expected = _reference_vicreg_loss(x, x)
        (expected_grad,) = torch.autograd.grad(expected, x)

        features = x.to(dtype=input_dtype)
        with torch.autocast(device_type="cpu", dtype=autocast_dtype):
            loss = VICRegLoss()(features, features)
        (grad,) = torch.autograd.grad(loss, features)

        assert torch.isfinite(loss)
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(grad, expected_grad.to(dtype=input_dtype))

    def test_forward__half_without_autocast(self) -> None:
        # The mean squared difference overflows in float16 even though the
        # correct loss and gradients are finite in float32.
        x = torch.tensor([[256.0, 1.0], [256.0, -1.0]], requires_grad=True)
        y = torch.zeros_like(x)
        loss_fn = VICRegLoss()
        expected = loss_fn(x, y)
        (expected_grad,) = torch.autograd.grad(expected, x)
        features = x.half()
        loss = loss_fn(features, y.half())
        (grad,) = torch.autograd.grad(loss, features)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(grad, expected_grad.half())

    def test_covariance_loss__center_in_float32(self) -> None:
        # These values are representable in bfloat16, but their mean is not.
        x = torch.tensor([[32.0, 32.0], [32.25, 32.25]], dtype=torch.bfloat16)
        torch.testing.assert_close(covariance_loss(x), covariance_loss(x.float()))

    # Old tests in unittest style, please add new tests to TestVICRegLoss using pytest.
    def test_forward_pass(self) -> None:
        loss = VICRegLoss()
        for bsz in range(2, 4):
            x0 = torch.randn((bsz, 32))
            x1 = torch.randn((bsz, 32))

            # symmetry
            l1 = loss(x0, x1)
            l2 = loss(x1, x0)
            assert l1.item() == pytest.approx(l2.item())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No cuda")
    def test_forward_pass_cuda(self) -> None:
        loss = VICRegLoss()
        for bsz in range(2, 4):
            x0 = torch.randn((bsz, 32)).cuda()
            x1 = torch.randn((bsz, 32)).cuda()

            # symmetry
            l1 = loss(x0, x1)
            l2 = loss(x1, x0)
            assert l1.item() == pytest.approx(l2.item())

    def test_forward_pass__error_batch_size_1(self) -> None:
        loss = VICRegLoss()
        x0 = torch.randn((1, 32))
        x1 = torch.randn((1, 32))
        with pytest.raises(AssertionError):
            loss(x0, x1)

    def test_forward_pass__error_different_shapes(self) -> None:
        loss = VICRegLoss()
        x0 = torch.randn((2, 32))
        x1 = torch.randn((2, 16))
        with pytest.raises(AssertionError):
            loss(x0, x1)

    def test_forward__compare(self) -> None:
        # Compare against original implementation.
        loss = VICRegLoss()
        x0 = torch.randn((2, 32))
        x1 = torch.randn((2, 32))
        assert loss(x0, x1).item() == _reference_vicreg_loss(x0, x1).item()

    def test_forward__compare_vicregl(self) -> None:
        # Compare against implementation in VICRegL.
        # Note: nu_param is set to 0.5 because our loss implementation follows the
        # original VICReg implementation and there is a slight difference between the
        # implementations in VICReg and VICRegL.
        loss = VICRegLoss(nu_param=0.5)
        x0 = torch.randn((2, 10, 32))
        x1 = torch.randn((2, 10, 32))
        assert loss(x0, x1) == pytest.approx(_reference_vicregl_vicreg_loss(x0, x1))


def _reference_vicreg_loss(
    x: Tensor,
    y: Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
) -> Tensor:
    # Original VICReg loss from:
    # https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L194
    def off_diagonal(x: Tensor) -> Tensor:
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    batch_size = x.shape[0]
    num_features = x.shape[-1]
    repr_loss = F.mse_loss(x, y)

    x = x - x.mean(dim=0)
    y = y - y.mean(dim=0)

    std_x = torch.sqrt(x.var(dim=0) + 0.0001)
    std_y = torch.sqrt(y.var(dim=0) + 0.0001)
    std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2

    cov_x = (x.T @ x) / (batch_size - 1)
    cov_y = (y.T @ y) / (batch_size - 1)
    cov_loss = off_diagonal(cov_x).pow_(2).sum().div(num_features) + off_diagonal(
        cov_y
    ).pow_(2).sum().div(num_features)

    loss = sim_coeff * repr_loss + std_coeff * std_loss + cov_coeff * cov_loss
    return loss


def _reference_vicregl_vicreg_loss(
    x: Tensor,
    y: Tensor,
    inv_coeff: float = 25.0,
    var_coeff: float = 25.0,
    cov_coeff: float = 1.0,
) -> Tensor:
    # Loss implementation from VICRegL:
    # https://github.com/facebookresearch/VICRegL/blob/803ae4c8cd1649a820f03afb4793763e95317620/main_vicregl.py#L284
    repr_loss = inv_coeff * F.mse_loss(x, y)

    x = x - x.mean(0)
    y = y - y.mean(0)

    std_x = torch.sqrt(x.var(dim=0) + 0.0001)
    std_y = torch.sqrt(y.var(dim=0) + 0.0001)
    std_loss = var_coeff * (
        torch.mean(F.relu(1.0 - std_x)) / 2 + torch.mean(F.relu(1.0 - std_y)) / 2
    )

    x = x.permute((1, 0, 2))
    y = y.permute((1, 0, 2))

    *_, sample_size, num_channels = x.shape
    non_diag_mask = ~torch.eye(num_channels, device=x.device, dtype=torch.bool)
    # Center features
    # centered.shape = NC
    x = x - x.mean(dim=-2, keepdim=True)
    y = y - y.mean(dim=-2, keepdim=True)

    cov_x = torch.einsum("...nc,...nd->...cd", x, x) / (sample_size - 1)
    cov_y = torch.einsum("...nc,...nd->...cd", y, y) / (sample_size - 1)
    cov_loss = (cov_x[..., non_diag_mask].pow(2).sum(-1) / num_channels) / 2 + (
        cov_y[..., non_diag_mask].pow(2).sum(-1) / num_channels
    ) / 2
    cov_loss = cov_loss.mean()
    cov_loss = cov_coeff * cov_loss

    return repr_loss + std_loss + cov_loss
