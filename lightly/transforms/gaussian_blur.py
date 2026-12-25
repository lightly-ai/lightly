# Copyright (c) 2020. Lightly AG and its affiliates.
# All Rights Reserved

import math
from typing import Tuple, Union

import numpy as np
import torch
from PIL import ImageFilter
from PIL.Image import Image
from torch import Tensor

from lightly.transforms.torchvision_v2_compatibility import functional as F


class GaussianBlur:
    """Implementation of random Gaussian blur.

    Utilizes Pillow's `ImageFilter.GaussianBlur` for PIL images and
    torchvision's functional `gaussian_blur` for tensors to apply a Gaussian
    blur with a certain probability. The blur is further randomized by sampling
    uniformly the standard deviation (sigma) of the Gaussian kernel.

    Attributes:
        prob:
            Probability with which the blur is applied.
        sigmas:
            Tuple of min and max value from which the std of the gaussian kernel is sampled.

    """

    def __init__(
        self,
        *,
        prob: float = 0.5,
        sigmas: Tuple[float, float] = (0.2, 2),
    ):
        self.prob = prob
        self.sigmas = sigmas

    def __call__(self, sample: Union[Tensor, Image]) -> Union[Tensor, Image]:
        """Blurs the image with a given probability.

        Args:
            sample:
                PIL image or tensor to which blur will be applied. Tensors keep their
                dtype, and (H, W) tensors are returned as (1, H, W).

        Returns:
            Blurred image or original image.
        """
        if isinstance(sample, Tensor) and sample.ndim == 2:
            # Always return (1, H, W), also when the blur is skipped.
            sample = sample.unsqueeze(0)

        prob = np.random.random_sample()
        if prob >= self.prob:
            return sample

        # Choose randomized std for Gaussian filtering.
        sigma = float(np.random.uniform(self.sigmas[0], self.sigmas[1]))
        if isinstance(sample, Tensor):
            return _blur_tensor(sample=sample, sigma=sigma)
        # Pillow calls the std "radius", see
        # https://github.com/lightly-ai/lightly/issues/1051.
        return sample.filter(ImageFilter.GaussianBlur(radius=sigma))


def _blur_tensor(sample: Tensor, sigma: float) -> Tensor:
    if sigma <= 0.0:
        return sample

    # Use an odd kernel covering +/- 3*sigma, clamped per axis because reflect
    # padding must be smaller than the image.
    height, width = sample.shape[-2:]
    kernel_size = 2 * math.ceil(3.0 * sigma) + 1
    kernel_w = min(kernel_size, 2 * width - 1)
    kernel_h = min(kernel_size, 2 * height - 1)

    # Older PyTorch versions don't support reflect padding in half precision on CPU.
    needs_fp32 = sample.device.type == "cpu" and sample.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    blurred: Tensor = sample.to(torch.float32) if needs_fp32 else sample

    # Blur each axis separately, torchvision would otherwise use a slow 2D kernel.
    blurred = F.gaussian_blur(blurred, kernel_size=[kernel_w, 1], sigma=[sigma, sigma])
    blurred = F.gaussian_blur(blurred, kernel_size=[1, kernel_h], sigma=[sigma, sigma])
    return blurred.to(sample.dtype)
