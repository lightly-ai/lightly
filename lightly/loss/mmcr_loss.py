import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lightly.utils.dist import gather


class MMCRLoss(nn.Module):
    """Implementation of the loss function from MMCR [0] using Manifold Capacity.
    All hyperparameters are set to the default values from the paper for ImageNet.

    The embeddings are L2-normalized before the nuclear norms are computed, as in
    the official implementation [1]. Without the normalization, the loss can be
    decreased without bound by scaling up the embeddings.

    - [0]: Efficient Coding of Natural Images using Maximum Manifold Capacity
        Representations, 2023, https://arxiv.org/pdf/2303.03307.pdf
    - [1]: https://github.com/ThomasYerxa/mmcr

    Attributes:
        lmda:
            The regularization parameter.
        gather_distributed:
            If True, the embeddings from all processes are gathered before the
            loss is computed, so the nuclear norm of the centroid matrix is taken
            over the global batch.

    Examples:
        >>> # initialize loss function
        >>> loss_fn = MMCRLoss()
        >>> transform = MMCRTransform(k=2)
        >>>
        >>> # transform images, then feed through encoder and projector
        >>> x = transform(x)
        >>> online = online_network(x)
        >>> momentum = momentum_network(x)
        >>>
        >>> # calculate loss
        >>> loss = loss_fn(online, momentum)
    """

    def __init__(self, lmda: float = 5e-3, gather_distributed: bool = False):
        """Initializes the MMCRLoss module with the specified lambda parameter.

        Args:
            lmda:
                The regularization parameter.
            gather_distributed:
                If True, the embeddings from all processes are gathered before the
                loss is computed, so the nuclear norm of the centroid matrix is
                taken over the global batch.

        Raises:
            ValueError: If lmda is less than 0.
            ValueError: If gather_distributed is True but torch.distributed is
                not available.
        """
        super().__init__()
        if lmda < 0:
            raise ValueError("lmda must be greater than or equal to 0")
        if gather_distributed and not dist.is_available():
            raise ValueError(
                "gather_distributed is True but torch.distributed is not available. "
                "Please set gather_distributed=False or install a torch version with "
                "distributed support."
            )

        self.lmda = lmda
        self.gather_distributed = gather_distributed

    def forward(self, online: Tensor, momentum: Tensor) -> Tensor:
        """Computes the MMCR loss for the online and momentum network outputs.

        Args:
            online:
                Output of the online network for the current batch. Expected to be
                of shape (batch_size, k, embedding_size), where k represents the
                number of randomly augmented views for each sample.
            momentum:
                Output of the momentum network for the current batch. Expected to be
                of shape (batch_size, k, embedding_size), where k represents the
                number of randomly augmented views for each sample.

        Returns:
            The computed loss value.
        """
        assert online.shape == momentum.shape, (
            "online and momentum need to have the same shape"
        )

        online = F.normalize(online, dim=-1)
        momentum = F.normalize(momentum, dim=-1)

        if self.gather_distributed and dist.is_initialized():
            if dist.get_world_size() > 1:
                online = torch.cat(gather(online), dim=0)
                momentum = torch.cat(gather(momentum), dim=0)

        B = online.shape[0]

        # Concatenate and calculate centroid
        z = torch.cat([online, momentum], dim=1)
        c = torch.mean(z, dim=1)  # B x D

        # Calculate loss. Only the singular values are needed, and svdvals skips
        # computing the singular vectors.
        loss: Tensor = -1.0 * torch.linalg.svdvals(c).sum()
        if self.lmda > 0:
            loss = loss + self.lmda * torch.linalg.svdvals(z).sum() / B

        return loss
