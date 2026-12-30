from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from lightly.loss.regularizer import CO2Regularizer


class TestCO2Regularizer:
    @pytest.mark.parametrize("bsz", range(1, 20))
    def test_forward_pass_no_memory_bank(self, bsz: int) -> None:
        reg = CO2Regularizer(memory_bank_size=0)
        batch_1 = torch.randn((bsz, 32))
        batch_2 = torch.randn((bsz, 32))

        # symmetry
        l1 = reg(batch_1, batch_2)
        l2 = reg(batch_2, batch_1)
        assert torch.allclose(l1, l2)

    @pytest.mark.parametrize("bsz", range(1, 20))
    def test_forward_pass_memory_bank(self, bsz: int) -> None:
        reg = CO2Regularizer(memory_bank_size=(4096, 32))
        batch_1 = torch.randn((bsz, 32))
        batch_2 = torch.randn((bsz, 32))

        l1 = reg(batch_1, batch_2)
        assert l1 > 0

    def test_forward__reference(self) -> None:
        torch.manual_seed(0)
        alpha, temperature = 0.7, 0.2
        batch_1 = torch.randn((4, 32))
        batch_2 = torch.randn((4, 32))
        reg = CO2Regularizer(alpha=alpha, t_consistency=temperature)

        loss = reg(batch_1, batch_2)

        similarity = F.normalize(batch_1, dim=1) @ F.normalize(batch_2, dim=1).T
        p = torch.softmax(similarity / temperature, dim=1)
        q = torch.softmax(similarity.T / temperature, dim=1)
        # KL(p || q) + KL(q || p) = sum((p - q) * (log(p) - log(q)))
        divergence = ((p - q) * (p.log() - q.log())).sum(dim=1).mean()
        assert torch.allclose(loss, alpha * 0.5 * divergence)

    @pytest.mark.parametrize("memory_bank_size", [0, (16, 32)])
    def test_forward__backward(self, memory_bank_size: int | tuple[int, int]) -> None:
        reg = CO2Regularizer(memory_bank_size=memory_bank_size)
        batch_1 = torch.randn((4, 32), requires_grad=True)
        batch_2 = torch.randn((4, 32), requires_grad=True)

        loss = reg(batch_1, batch_2)
        loss.backward()

        # The regularizer must stay attached to the graph, otherwise adding it to
        # a loss has no effect on training.
        assert batch_1.grad is not None
        assert batch_2.grad is not None
        assert batch_1.grad.abs().sum() > 0
        assert batch_2.grad.abs().sum() > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No cuda")
    @pytest.mark.parametrize("bsz", range(1, 20))
    def test_forward_pass_cuda_no_memory_bank(self, bsz: int) -> None:
        reg = CO2Regularizer(memory_bank_size=0)
        batch_1 = torch.randn((bsz, 32)).cuda()
        batch_2 = torch.randn((bsz, 32)).cuda()

        # symmetry
        l1 = reg(batch_1, batch_2)
        l2 = reg(batch_2, batch_1)
        assert torch.allclose(l1, l2)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No cuda")
    @pytest.mark.parametrize("bsz", range(1, 20))
    def test_forward_pass_cuda_memory_bank(self, bsz: int) -> None:
        reg = CO2Regularizer(memory_bank_size=(4096, 32))
        batch_1 = torch.randn((bsz, 32)).cuda()
        batch_2 = torch.randn((bsz, 32)).cuda()

        # symmetry
        l1 = reg(batch_1, batch_2)
        assert l1 > 0
