import math

import pytest
import torch
import torch.nn.functional as F
from pytest_mock import MockerFixture
from torch import Tensor
from torch import distributed as dist

from lightly.loss.mmcr_loss import MMCRLoss
from tests.ddp_helpers import NUM_PROCESSES, USE_PYTEST_POOL


def _mmcr_loss_reference(online: Tensor, momentum: Tensor) -> Tensor:
    # Loss of the official implementation with lmbda=0 and distributed=False:
    # https://github.com/ThomasYerxa/mmcr/blob/main/mmcr/imagenet/loss_mmcr_momentum.py
    # Inputs are rearranged from (B, k, D) to the official (B, D, k) layout.
    z_local = F.normalize(online, dim=-1).transpose(1, 2)
    z_m_local = F.normalize(momentum, dim=-1).transpose(1, 2)
    centroids = (torch.mean(z_local, dim=-1) + torch.mean(z_m_local, dim=-1)) * 0.5
    loss: Tensor = -1.0 * torch.linalg.svdvals(centroids).sum()
    return loss


def _forward_worker(
    rank: int, world_size: int, online: Tensor, momentum: Tensor
) -> Tensor:
    # Pool worker: each rank computes the loss on its own shard of the batch.
    loss_fn = MMCRLoss(gather_distributed=True)
    loss: Tensor = loss_fn(
        online.chunk(world_size)[rank], momentum.chunk(world_size)[rank]
    )
    return loss.detach()


def _gradient_worker(
    rank: int, world_size: int, online: Tensor, momentum: Tensor
) -> Tensor:
    # Pool worker: backward on one rank, returns the gradient of its shard.
    online_shard = online.chunk(world_size)[rank].clone().requires_grad_(True)
    loss_fn = MMCRLoss(gather_distributed=True)
    loss_fn(online_shard, momentum.chunk(world_size)[rank]).backward()
    assert online_shard.grad is not None
    return online_shard.grad


class TestMMCRLoss:
    def test__gather_distributed(self, mocker: MockerFixture) -> None:
        mock_is_available = mocker.patch.object(dist, "is_available", return_value=True)
        MMCRLoss(gather_distributed=True)
        mock_is_available.assert_called_once()

    def test__gather_distributed_dist_not_available(
        self, mocker: MockerFixture
    ) -> None:
        mock_is_available = mocker.patch.object(
            dist, "is_available", return_value=False
        )
        with pytest.raises(ValueError):
            MMCRLoss(gather_distributed=True)
        mock_is_available.assert_called_once()

    def test__gather_distributed_without_process_group(self) -> None:
        # Without an initialized process group, gathering is a no-op.
        assert not dist.is_initialized()
        torch.manual_seed(0)
        online = torch.randn(8, 2, 32)
        momentum = torch.randn(8, 2, 32)

        loss = MMCRLoss(gather_distributed=True)(online, momentum)
        loss_ref = MMCRLoss(gather_distributed=False)(online, momentum)

        assert torch.allclose(loss, loss_ref)

    def test__loss_matches_reference_loss(self) -> None:
        torch.manual_seed(0)
        online = torch.randn(32, 2, 64)
        momentum = torch.randn(32, 2, 64)

        loss = MMCRLoss(lmda=0.0)(online, momentum)
        loss_ref = _mmcr_loss_reference(online, momentum)

        assert torch.allclose(loss, loss_ref, atol=1e-5)

    @pytest.mark.parametrize("lmda", [0.0, 5e-3])
    def test__loss_is_scale_invariant(self, lmda: float) -> None:
        # Without normalization the loss decreases without bound as the
        # embeddings are scaled up. See #1599.
        torch.manual_seed(0)
        online = torch.randn(8, 2, 32)
        momentum = torch.randn(8, 2, 32)
        loss_fn = MMCRLoss(lmda=lmda)

        loss = loss_fn(online, momentum)
        loss_scaled = loss_fn(1000 * online, 0.01 * momentum)

        assert torch.allclose(loss, loss_scaled, atol=1e-5)

    @pytest.mark.parametrize("lmda", [0.0, 5e-3])
    def test__loss_value_orthogonal_and_collapsed(self, lmda: float) -> None:
        bs, k, dim = 4, 2, 16
        loss_fn = MMCRLoss(lmda=lmda)
        # Each sample's views share one direction, so every per-sample matrix has
        # a single singular value sqrt(2 * k).
        local_term = lmda * math.sqrt(2 * k)

        # Orthogonal centroids: the centroid matrix has bs singular values of 1.
        orthogonal = 3 * torch.eye(dim)[:bs].unsqueeze(1).repeat(1, k, 1)
        loss = loss_fn(orthogonal, orthogonal)
        assert loss.item() == pytest.approx(-bs + local_term, abs=1e-5)

        # Collapsed centroids: the centroid matrix has rank 1 with a singular
        # value of sqrt(bs), so the loss is higher.
        collapsed = 3 * torch.ones(bs, k, dim)
        loss = loss_fn(collapsed, collapsed)
        assert loss.item() == pytest.approx(-math.sqrt(bs) + local_term, abs=1e-5)

    @pytest.mark.DDP
    @pytest.mark.skipif(not USE_PYTEST_POOL, reason="DDP pool is not available")
    def test__gather_distributed_forward_matches_non_distributed(self) -> None:
        # Each rank holds a different shard; after gathering, every rank must
        # compute the loss of the full batch.
        torch.manual_seed(0)
        online = torch.randn(16, 2, 32)
        momentum = torch.randn(16, 2, 32)

        losses = pytest.pool.starmap(  # type: ignore[attr-defined]
            _forward_worker,
            [(rank, NUM_PROCESSES, online, momentum) for rank in range(NUM_PROCESSES)],
        )
        loss_truth = MMCRLoss(gather_distributed=False)(online, momentum)

        assert all(torch.allclose(loss, loss_truth, atol=1e-5) for loss in losses)

    @pytest.mark.DDP
    @pytest.mark.skipif(not USE_PYTEST_POOL, reason="DDP pool is not available")
    def test__gather_distributed_gradient_matches_non_distributed(self) -> None:
        # The gather sums the gradients of the identical per-rank losses, so each
        # shard gets world_size times its full-batch gradient. DDP then averages
        # the parameter gradients over the ranks, which cancels the factor.
        torch.manual_seed(0)
        online = torch.randn(16, 2, 32)
        momentum = torch.randn(16, 2, 32)

        grads = pytest.pool.starmap(  # type: ignore[attr-defined]
            _gradient_worker,
            [(rank, NUM_PROCESSES, online, momentum) for rank in range(NUM_PROCESSES)],
        )
        online_ref = online.clone().requires_grad_(True)
        MMCRLoss(gather_distributed=False)(online_ref, momentum).backward()
        assert online_ref.grad is not None
        grads_ref = online_ref.grad.chunk(NUM_PROCESSES)

        assert all(
            torch.allclose(grad, NUM_PROCESSES * grad_ref, atol=1e-5)
            for grad, grad_ref in zip(grads, grads_ref)
        )

    def test_forward(self) -> None:
        bs = 3
        dim = 128
        k = 32

        loss_fn = MMCRLoss()
        online = torch.randn(bs, k, dim)
        momentum = torch.randn(bs, k, dim)

        loss_fn(online, momentum)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No cuda")
    def test_forward_cuda(self) -> None:
        bs = 3
        dim = 128
        k = 32

        loss_fn = MMCRLoss()
        online = torch.randn(bs, k, dim).cuda()
        momentum = torch.randn(bs, k, dim).cuda()

        loss_fn(online, momentum)

    def test_loss_value(self) -> None:
        """If all values are zero, the loss should be zero."""
        bs = 3
        dim = 128
        k = 32

        loss_fn = MMCRLoss()
        online = torch.zeros(bs, k, dim)
        momentum = torch.zeros(bs, k, dim)

        loss = loss_fn(online, momentum)
        assert loss == 0.0

    def test_lambda_value_error(self) -> None:
        """If lambda is negative, a ValueError should be raised."""
        with pytest.raises(ValueError):
            MMCRLoss(lmda=-1)

    def test_shape_assertion_forward(self) -> None:
        bs = 3
        dim = 128
        k = 32

        loss_fn = MMCRLoss()
        online = torch.randn(bs, k, dim)
        momentum = torch.randn(bs, k, dim + 1)

        with pytest.raises(AssertionError):
            loss_fn(online, momentum)
