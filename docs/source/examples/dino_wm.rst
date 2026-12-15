.. _dino_wm:

DINO-WM
=======

DINO-WM [0]_ is a latent world model whose encoder is a frozen, pretrained
DINOv2 [1]_ instead of one trained from scratch. It predicts the embedding of
the next frame from the embeddings of the past frames and the actions that were
taken, and it never reconstructs pixels.

The frozen CLS token loses the spatial detail that planning needs, so the
predictor reads every patch token of a frame. Because the encoder is frozen it
cannot collapse, so training is plain MSE with no SIGReg, no stop-gradient and
no exponential moving average.

.. warning::

    The ``world_model`` modules are experimental. Their shapes and signatures
    may change in a minor release.

Key Components
--------------

- **Encoder**: A pretrained DINOv2 with frozen weights maps a frame to one
  token per patch, of shape ``(B, T, P, D)``. The example loads
  ``vit_small_patch14_dinov2.lvd142m`` from timm and drops its CLS token.
  Freezing the encoder is what removes the collapse risk; the predictor and the
  action encoder are the only trained parameters.
- **Action encoder**: :class:`lightly.models.modules.ActionEncoder` maps a
  low-dimensional action vector to the width of the predictor.
- **Predictor**: :class:`lightly.models.modules.LatentDynamicsPredictor` reads
  the patch tokens and is built with ``action_conditioning="concat"``, which
  concatenates the action embedding onto every patch token of its frame before
  the input projection. The causal mask stays frame-level, so a patch sees every
  patch of its own and earlier frames, and never a later frame.
- **Loss**: plain MSE between the predicted and the observed patch embeddings
  of the next frame.

Good to Know
------------

- **Why patches and not the CLS token**: planning scores candidate actions from
  the predicted embeddings, so the prediction has to keep the spatial layout of
  the frame. A single CLS token per frame discards it.
- **No regularizer**: an encoder that cannot move cannot collapse, so the
  SIGReg term of :ref:`LeWM <lewm>` is unnecessary here. The predictor still has
  to learn the dynamics from the frozen features.
- **Per-(frame, patch) positional embedding**: the predictor accepts
  ``num_patches`` (default ``1``; set to ``256`` in the DINO-WM example) and
  learns a positional embedding per ``(frame, patch)`` token.
- **Decoder optional**: a pixel decoder is only used to visualize a rollout and
  is not part of the prediction the planner reads.

Reference:

    .. [0] `DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot
        Planning, 2024 <https://arxiv.org/abs/2411.04983>`_
    .. [1] `DINOv2: Learning Robust Visual Features without Supervision, 2023
        <https://arxiv.org/abs/2304.07193>`_

.. note::

    This example requires `TIMM
    <https://github.com/huggingface/pytorch-image-models>`_ to be installed

    .. code-block:: bash

        pip install "lightly[timm]"

.. tabs::
    .. tab:: PyTorch

        This example generates its own trajectories, so it runs without an
        environment or a recorded dataset. It can be run from the command line
        with::

            python examples/pytorch/dino_wm.py

        .. literalinclude:: ../../../examples/pytorch/dino_wm.py
