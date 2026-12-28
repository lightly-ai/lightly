import pytest
import torch
import torch.nn.functional as F
from pytest_mock import MockerFixture
from torch import distributed as dist
from torch import nn
from torch.optim import SGD

from lightly.loss import msn_loss
from lightly.loss.msn_loss import MSNLoss
from lightly.models.modules.heads import MSNProjectionHead


class TestMSNLoss:
    def test__gather_distributed(self, mocker: MockerFixture) -> None:
        mock_is_available = mocker.patch.object(dist, "is_available", return_value=True)
        MSNLoss(gather_distributed=True)
        mock_is_available.assert_called_once()

    def test__gather_distributed_dist_not_available(
        self, mocker: MockerFixture
    ) -> None:
        mock_is_available = mocker.patch.object(
            dist, "is_available", return_value=False
        )
        with pytest.raises(ValueError):
            MSNLoss(gather_distributed=True)
        mock_is_available.assert_called_once()

    def test__init__temperature(self) -> None:
        MSNLoss(temperature=1.0)
        with pytest.raises(ValueError):
            MSNLoss(temperature=0.0)
        with pytest.raises(ValueError):
            MSNLoss(temperature=-1.0)

    def test__init__sinkhorn_iterations(self) -> None:
        MSNLoss(sinkhorn_iterations=0)
        with pytest.raises(ValueError):
            MSNLoss(sinkhorn_iterations=-1)

    def test_prototype_probabilitiy(self) -> None:
        torch.manual_seed(0)
        queries = F.normalize(torch.rand((8, 10)), dim=1)
        prototypes = F.normalize(torch.rand((4, 10)), dim=1)
        prob = msn_loss.prototype_probabilities(queries, prototypes, temperature=0.5)
        assert prob.shape == (8, 4)
        assert prob.max() < 1.0
        assert prob.min() > 0.0

        # verify sharpening
        prob1 = msn_loss.prototype_probabilities(queries, prototypes, temperature=0.1)
        # same prototypes should be assigned regardless of temperature
        assert torch.all(prob.argmax(dim=1) == prob1.argmax(dim=1))
        # probabilities of selected prototypes should be higher for lower temperature
        assert torch.all(prob.max(dim=1)[0] < prob1.max(dim=1)[0])

    def test_sharpen(self) -> None:
        torch.manual_seed(0)
        prob = torch.rand((8, 10))
        p0 = msn_loss.sharpen(prob, temperature=0.5)
        p1 = msn_loss.sharpen(prob, temperature=0.1)
        # indices of max probabilities should be the same regardless of temperature
        assert torch.all(p0.argmax(dim=1) == p1.argmax(dim=1))
        # max probabilities should be higher for lower temperature
        assert torch.all(p0.max(dim=1)[0] < p1.max(dim=1)[0])

    @pytest.mark.parametrize(
        "dtype, temperature",
        [
            (torch.float16, 0.25),
            (torch.bfloat16, 0.05),
            (torch.float32, 0.05),
            (torch.float64, 0.005),
        ],
    )
    def test_sharpen_small_probabilities(
        self, dtype: torch.dtype, temperature: float
    ) -> None:
        probabilities = torch.full((2, 256), 1 / 256, dtype=dtype)
        probabilities[1, 0] = 0
        probabilities[1, 1] = 2 / 256

        actual = msn_loss.sharpen(probabilities, temperature=temperature)
        expected = F.softmax(probabilities.double().log() / temperature, dim=1)
        torch.testing.assert_close(actual, expected.to(dtype))
        assert actual[1, 0] == 0

    def test_low_temperature_loss_and_gradient(self) -> None:
        # Each target is equally similar to all 16 prototypes. Raising 1/16
        # to the 40th power directly would underflow in float32.
        anchors = torch.eye(2, 16, requires_grad=True)
        criterion = MSNLoss(temperature=1.0, regularization_weight=0.0)
        loss = criterion(
            anchors=anchors,
            targets=torch.ones_like(anchors),
            prototypes=torch.eye(16),
            target_sharpen_temperature=0.025,
        )
        expected = -F.log_softmax(F.normalize(anchors, dim=1), dim=1).mean()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, anchors)[0],
            torch.autograd.grad(expected, anchors)[0],
        )

    def test_sinkhorn(self) -> None:
        torch.manual_seed(0)
        prob = torch.rand((8, 10))
        out = msn_loss.sinkhorn(prob)
        assert torch.all(prob != out)

    def test_sinkhorn_no_iter(self) -> None:
        torch.manual_seed(0)
        prob = torch.rand((8, 10))
        out = msn_loss.sinkhorn(prob, iterations=0)
        assert torch.all(prob == out)

    @pytest.mark.parametrize("num_target_views", range(1, 4))
    def test_forward(self, num_target_views: int) -> None:
        torch.manual_seed(0)
        criterion = MSNLoss()
        anchors = torch.rand((8 * num_target_views, 10))
        targets = torch.rand((8, 10))
        prototypes = torch.rand((4, 10), requires_grad=True)
        criterion(anchors, targets, prototypes)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No cuda")
    def test_forward_cuda(self) -> None:
        torch.manual_seed(0)
        criterion = MSNLoss()
        anchors = torch.rand((8 * 2, 10)).cuda()
        targets = torch.rand((8, 10)).cuda()
        prototypes = torch.rand((4, 10), requires_grad=True).cuda()
        criterion(anchors, targets, prototypes)

    def test_backward(self) -> None:
        torch.manual_seed(0)
        head = MSNProjectionHead(5, 16, 6)
        criterion = MSNLoss()
        optimizer = SGD(head.parameters(), lr=0.1)
        anchors = torch.rand((8 * 4, 5))
        targets = torch.rand((8, 5))
        prototypes = nn.Linear(6, 4).weight  # 4 prototypes with dim 6
        optimizer.zero_grad()
        anchors = head(anchors)
        with torch.no_grad():
            targets = head(targets)
        loss = criterion(anchors, targets, prototypes)
        loss.backward()
        first_layer = head.layers[0]
        assert isinstance(first_layer, nn.Linear)
        weights_before = first_layer.weight.detach().clone()
        optimizer.step()
        weights_after = first_layer.weight.detach()
        # backward pass should update weights
        assert not torch.equal(weights_before, weights_after)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No cuda")
    def test_backward_cuda(self) -> None:
        torch.manual_seed(0)
        head = MSNProjectionHead(5, 16, 6)
        head.to("cuda")
        criterion = MSNLoss()
        optimizer = SGD(head.parameters(), lr=0.1)
        anchors = torch.rand((8 * 4, 5)).cuda()
        targets = torch.rand((8, 5)).cuda()
        prototypes = nn.Linear(6, 4).weight.cuda()  # 4 prototypes with dim 6
        optimizer.zero_grad()
        anchors = head(anchors)
        with torch.no_grad():
            targets = head(targets)
        loss = criterion(anchors, targets, prototypes)
        loss.backward()
        first_layer = head.layers[0]
        assert isinstance(first_layer, nn.Linear)
        weights_before = first_layer.weight.detach().clone()
        optimizer.step()
        weights_after = first_layer.weight.detach()
        # backward pass should update weights
        assert not torch.equal(weights_before, weights_after)
