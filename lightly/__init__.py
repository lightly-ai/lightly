"""PyTorch components for self-supervised learning on images.

Use ``lightly.data.LightlyDataset`` to load images and
``lightly.transforms`` to create augmented views. Combine a PyTorch backbone
with a projection head from ``lightly.models.modules`` and an objective from
``lightly.loss``. For example, SimCLR pairs ``SimCLRProjectionHead`` with
``NTXentLoss`` and trains on two views of each image.

For runnable training examples, see
https://docs.lightly.ai/self-supervised-learning/examples/models.html.
"""

# Copyright (c) 2020. Lightly AG and its affiliates.
# All Rights Reserved

__name__ = "lightly"
__version__ = "1.6.1"
