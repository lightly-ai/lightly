"""Predictors that map a history of embeddings and optional actions to the future.

The predictor is the part that a latent world model has. It reads the embeddings
of the past frames and, optionally, the actions that were taken, and it returns
embeddings of future frames. It never sees pixels, so an encoder trained
alongside it and a frozen pretrained encoder are interchangeable.

- [0]: LeWorldModel, 2026, https://arxiv.org/abs/2603.19312
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

ActionConditioning = Literal["adaln", "concat"]
"""How the action embedding reaches the transformer.

``"adaln"`` modulates every block (LeWM); ``"concat"`` concatenates the action
embedding onto every token before the input projection (DINO-WM).
"""

# torch added scaled_dot_product_attention in 2.0. The package still declares
# torch>=1.10, so the fused kernel is optional at import time. A predictor built
# on a torch without it fails loudly in __init__ rather than running a slower
# manual attention path.
_FUSED_ATTENTION_AVAILABLE = hasattr(nn.functional, "scaled_dot_product_attention")


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """Apply an adaptive layer norm (AdaLN) modulation."""
    return x * (1 + scale) + shift


class AdaLNZero(nn.Sequential):
    """AdaLN-Zero conditioning projection.

    Maps a conditioning embedding of shape ``(..., hidden_dim)`` to the six
    per-sublayer modulation parameters (shift, scale and gate for the attention
    and the MLP sublayers), returned concatenated as ``(..., 6 * hidden_dim)``;
    the caller splits them with ``chunk(6, dim=-1)``. The projection is
    zero-initialized, so a block conditioned by it is the identity at
    initialization (AdaLN-Zero).

    ``AdaLNZero`` subclasses :class:`~torch.nn.Sequential` so the linear layer
    stays at child index ``1``, which keeps the parameter names stable.

    .. warning::

        Experimental. This module may change in a minor release.
    """

    def __init__(self, hidden_dim: int) -> None:
        """Initialize the AdaLN-Zero projection.

        Args:
            hidden_dim: Width of the conditioning embedding and the transformer.
        """
        proj = nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
        nn.init.zeros_(proj.weight)
        nn.init.zeros_(proj.bias)
        super().__init__(nn.SiLU(), proj)


class PredictorBlock(nn.Module):
    """Transformer block with optional AdaLN-Zero conditioning.

    .. warning::

        Experimental. This block may change in a minor release.

    With ``conditional=True`` the block follows the AdaLN-Zero scheme of DiT: a
    per-timestep conditioning embedding ``cond`` produces the shift, scale and
    gate parameters, and the gate projections start at zero so the block is an
    identity at initialization. ``cond`` is opaque -- an action embedding for
    LeWM, a diffusion timestep or a goal embedding for another method.

    With ``conditional=False`` the block is a plain pre-norm transformer block
    that ignores ``cond``, which is the actionless / unconditional predictor.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        conditional: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.conditional = conditional

        # A conditional block gets its affine parameters from the AdaLN
        # modulation, so its norms are affine-free; an unconditional block keeps
        # the usual learnable LayerNorm affine instead.
        affine = not conditional
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=affine, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=affine, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.proj_drop = nn.Dropout(dropout)
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

        # AdaLN-Zero: the projection is zero-initialized, so the gates start at
        # zero and the block is the identity at initialization.
        self.adaln: AdaLNZero | None = AdaLNZero(hidden_dim) if conditional else None

    def _attention(self, x: Tensor, attn_mask: Tensor | None) -> Tensor:
        batch_size, seq_len, hidden_dim = x.shape
        qkv = self.qkv(x).reshape(
            batch_size, seq_len, 3, self.num_heads, hidden_dim // self.num_heads
        )
        # (3, B, num_heads, seq_len, head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        dropout_p = self.dropout if self.training else 0.0
        out = nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p
        )
        out = out.transpose(1, 2).reshape(batch_size, seq_len, hidden_dim)
        projected: Tensor = self.proj_drop(self.proj(out))
        return projected

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor | None = None,
        cond: Tensor | None = None,
    ) -> Tensor:
        adaln = self.adaln
        if adaln is None:
            x = x + self._attention(self.norm1(x), attn_mask)
            x = x + self.mlp(self.norm2(x))
            return x
        if cond is None:
            raise ValueError("cond is required when the block is conditional.")
        params = adaln(cond).chunk(6, dim=-1)
        shift_attn, scale_attn, gate_attn = params[0], params[1], params[2]
        shift_mlp, scale_mlp, gate_mlp = params[3], params[4], params[5]
        x = x + gate_attn * self._attention(
            _modulate(self.norm1(x), shift_attn, scale_attn), attn_mask
        )
        x = x + gate_mlp * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class LatentDynamicsPredictor(nn.Module):
    """Predicts the next frame embedding from past embeddings and optional actions.

    .. warning::

        Experimental. The shapes and signatures here may change in a minor
        release while the remaining world model methods are added.

    The predictor is a transformer over a sequence of frame embeddings. With
    ``causal=True`` frame ``t`` attends to the frames ``0`` to ``t``, and
    position information is a learned embedding over frames. With
    ``conditional=True`` (LeWM) the action embedding of frame ``t`` conditions
    the prediction for that frame, in one of two ways: ``action_conditioning="adaln"``
    (the default) turns the action embedding into the shift, scale and gate
    parameters of every transformer block, which is the AdaLN-Zero conditioning
    that LeWM uses, and ``action_conditioning="concat"`` concatenates the action
    embedding onto every token of its frame before the input projection, which is
    what DINO-WM does. With ``conditional=False`` the predictor takes no actions
    and its blocks are plain transformer blocks -- the actionless predictor.

    A frame is normally one token, an embedding of shape ``(B, T, input_dim)``.
    Passing ``(B, T, P, input_dim)`` instead reads one token per patch, which a
    frozen encoder such as DINOv2 needs because its CLS token drops the spatial
    detail that planning uses. Every ``(frame, patch)`` token learns its own
    positional embedding, and the causal mask stays frame-level: a patch sees
    every patch of its own and earlier frames. A patch-level prediction has
    shape ``(B, T, P, output_dim)``.

    Reference:
        LeWorldModel, 2026, https://arxiv.org/abs/2603.19312
        DINO-WM, 2024, https://arxiv.org/abs/2411.04983

    Attributes:
        num_frames: Maximum number of frames in the context window.
        num_patches: Number of tokens per frame expected by ``forward``.
        input_dim: Dimension of an input token.
        output_dim: Dimension of a predicted token.
        conditional: Whether the predictor conditions on actions.
        action_conditioning: How the action embedding conditions the blocks.
        causal: Whether frame ``t`` attends only to frames ``0`` to ``t``.

    Examples:
        >>> predictor = LatentDynamicsPredictor(
        ...     num_frames=4, input_dim=192, hidden_dim=384, depth=6, num_heads=6
        ... )
        >>> emb = torch.randn(8, 4, 192)  # (batch, time, dim)
        >>> action_emb = torch.randn(8, 4, 192)
        >>> pred = predictor(emb, action_emb=action_emb)  # (8, 4, 192)
        >>> # pred[:, t] is the prediction of emb[:, t + 1]
        >>>
        >>> # An actionless predictor takes no action embeddings:
        >>> predictor = LatentDynamicsPredictor(
        ...     num_frames=4,
        ...     input_dim=192,
        ...     hidden_dim=384,
        ...     depth=6,
        ...     num_heads=6,
        ...     conditional=False,
        ... )
        >>> pred = predictor(emb)  # (8, 4, 192)
        >>>
        >>> # One token per patch, with the action concatenated onto every token:
        >>> predictor = LatentDynamicsPredictor(
        ...     num_frames=4,
        ...     num_patches=256,
        ...     input_dim=192,
        ...     hidden_dim=384,
        ...     depth=6,
        ...     num_heads=6,
        ...     action_conditioning="concat",
        ... )
        >>> patches = torch.randn(8, 4, 256, 192)  # (batch, time, patches, dim)
        >>> pred = predictor(patches, action_emb=action_emb)  # (8, 4, 256, 192)
    """

    def __init__(
        self,
        *,
        num_frames: int,
        input_dim: int,
        hidden_dim: int,
        depth: int,
        num_heads: int,
        num_patches: int = 1,
        output_dim: int | None = None,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        conditional: bool = True,
        action_conditioning: ActionConditioning = "adaln",
        causal: bool = True,
    ) -> None:
        """Initialize the latent dynamics predictor.

        All arguments are keyword-only.

        Args:
            num_frames: Maximum number of frames in the context window.
            input_dim:
                Dimension of an input token. Action embeddings are expected to
                have the same width. A patch-level input carries one token per
                patch of this width.
            hidden_dim: Width of the transformer.
            depth: Number of transformer blocks.
            num_heads: Number of attention heads.
            num_patches:
                Number of patch tokens per frame. Defaults to ``1`` for
                frame-level inputs.
            output_dim: Dimension of the output. Defaults to ``input_dim``.
            mlp_ratio: Width of the block MLP relative to ``hidden_dim``.
            dropout: Dropout probability inside the transformer.
            conditional:
                If True (default), the predictor conditions on an action
                embedding according to ``action_conditioning`` and ``forward``
                requires ``action_emb``. If False, the predictor takes no actions
                and its blocks are plain transformer blocks.
            action_conditioning:
                How ``action_emb`` reaches the transformer when ``conditional``
                is True. ``"adaln"`` (default) modulates every block per frame.
                ``"concat"`` concatenates the action embedding onto every token
                of its frame before the input projection, so the blocks carry no
                AdaLN modulation.
            causal:
                If True (default), frame ``t`` attends only to frames ``0`` to
                ``t``. Set False for a bidirectional predictor.
        """
        super().__init__()
        if not _FUSED_ATTENTION_AVAILABLE:
            raise RuntimeError(
                "LatentDynamicsPredictor needs "
                "torch.nn.functional.scaled_dot_product_attention, which torch "
                "added in 2.0. Upgrade to torch>=2.0."
            )
        if num_frames <= 0:
            raise ValueError("num_frames must be a positive integer.")
        if num_patches <= 0:
            raise ValueError("num_patches must be a positive integer.")
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads "
                f"({num_heads})."
            )
        if action_conditioning not in ("adaln", "concat"):
            raise ValueError(
                'action_conditioning must be "adaln" or "concat", got '
                f"{action_conditioning!r}."
            )

        self.num_frames = num_frames
        self.num_patches = num_patches
        self.input_dim = input_dim
        self.output_dim = output_dim if output_dim is not None else input_dim
        self.conditional = conditional
        self.action_conditioning = action_conditioning
        self.causal = causal

        # Concatenated conditioning widens the token, so the input projection
        # reads the token twice. AdaLN conditioning leaves the token alone and
        # projects the action separately.
        concatenates_action = conditional and action_conditioning == "concat"
        # A concatenated action is already part of every token, so no block
        # modulates itself on the action as well.
        blocks_conditional = conditional and action_conditioning == "adaln"

        self.input_proj = nn.Linear(
            input_dim * 2 if concatenates_action else input_dim, hidden_dim
        )
        self.output_proj = nn.Linear(hidden_dim, self.output_dim)
        self.action_proj = (
            nn.Linear(input_dim, hidden_dim) if blocks_conditional else None
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_frames * num_patches, hidden_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [
                PredictorBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    conditional=blocks_conditional,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def _causal_mask(self, num_frames: int, device: torch.device) -> Tensor:
        """Build a boolean mask that allows frame t to attend to frames <= t."""
        frame_idx = torch.arange(num_frames, device=device)
        return frame_idx[:, None] >= frame_idx[None, :]

    def _frame_causal_mask(
        self, num_frames: int, num_patches: int, device: torch.device
    ) -> Tensor:
        """A frame t token attends to every token of frames <= t.

        The mask is over the flattened ``(num_frames * num_patches)`` token
        sequence, which is how the patches of all frames go through attention.
        """
        frame_mask = self._causal_mask(num_frames, device)
        return frame_mask.repeat_interleave(num_patches, dim=0).repeat_interleave(
            num_patches, dim=1
        )

    def forward(self, embeddings: Tensor, action_emb: Tensor | None = None) -> Tensor:
        """Predict the next frame embedding for every frame in the context.

        Args:
            embeddings:
                Frame embeddings of shape ``(B, T, input_dim)``, or patch
                embeddings of shape ``(B, T, P, input_dim)`` with one token per
                patch. ``P`` must match ``num_patches``.
            action_emb:
                Action embeddings of shape ``(B, T, input_dim)``, required when
                the predictor is conditional and ``None`` otherwise. They carry
                one embedding per frame whichever form ``embeddings`` takes.

                ``action_emb[:, t]`` is the action taken **at** frame ``t``,
                which leads to frame ``t + 1``. A shape check cannot catch a
                phase error here, so a training step reads::

                    predicted = predictor(emb[:, :-1], action_emb=act[:, :-1])
                    target = emb[:, 1:]

        Returns:
            Predicted embeddings of shape ``(B, T, output_dim)``, or
            ``(B, T, P, output_dim)`` for a patch-level input. Entry ``t``
            predicts the frame embedding at ``t + 1``, so the last entry has no
            target inside the clip.
        """
        if embeddings.ndim not in (3, 4):
            raise ValueError(
                "embeddings must have shape (B, T, input_dim) or "
                "(B, T, P, input_dim), got "
                f"{tuple(embeddings.shape)}."
            )
        is_patch_level = embeddings.ndim == 4
        batch_size, num_frames = embeddings.shape[:2]
        num_patches = embeddings.shape[2] if is_patch_level else 1
        if num_frames > self.num_frames:
            raise ValueError(
                f"embeddings have {num_frames} frames, but the predictor "
                f"context window is {self.num_frames}."
            )
        if num_patches != self.num_patches:
            raise ValueError(
                f"embeddings have {num_patches} patches per frame, but the "
                f"predictor was configured with num_patches={self.num_patches}."
            )

        if self.conditional:
            if action_emb is None:
                raise ValueError(
                    "action_emb is required for a conditional predictor "
                    "(conditional=True)."
                )
            if action_emb.ndim != 3 or action_emb.shape[:2] != (
                batch_size,
                num_frames,
            ):
                raise ValueError(
                    "action_emb must have shape (B, T, input_dim) matching embeddings, "
                    f"got {tuple(action_emb.shape)} and {tuple(embeddings.shape)}."
                )
            cond = (
                self.action_proj(action_emb) if self.action_proj is not None else None
            )
        else:
            if action_emb is not None:
                raise ValueError(
                    "action_emb must be None for an unconditional predictor "
                    "(conditional=False)."
                )
            cond = None

        # Flatten the patches of a frame into the token sequence; positional
        # embeddings are learned per (frame, patch) token across the sequence.
        if is_patch_level:
            x = embeddings.reshape(batch_size, num_frames * num_patches, self.input_dim)
        else:
            x = embeddings

        if self.conditional and self.action_conditioning == "concat":
            assert action_emb is not None
            # Broadcast the action embedding of a frame onto every token of that
            # frame, then concatenate it onto the token before the projection.
            action_per_token = action_emb.repeat_interleave(num_patches, dim=1)
            x = self.input_proj(torch.cat([x, action_per_token], dim=-1))
        else:
            x = self.input_proj(x)

        x = x + self.pos_embed[:, : num_frames * num_patches]
        if not self.causal:
            attn_mask = None
        elif is_patch_level:
            attn_mask = self._frame_causal_mask(num_frames, num_patches, x.device)
        else:
            attn_mask = self._causal_mask(num_frames, x.device)
        # AdaLN conditioning is per frame, so it repeats over the patches of the
        # frame; a concatenated or absent action leaves `cond` None.
        if cond is not None:
            cond = cond.repeat_interleave(num_patches, dim=1)
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask, cond=cond)
        out: Tensor = self.output_proj(self.norm(x))
        if is_patch_level:
            out = out.reshape(batch_size, num_frames, num_patches, self.output_dim)
        return out

    def rollout(
        self,
        embeddings: Tensor,
        action_emb: Tensor | None = None,
        steps: int = 1,
    ) -> Tensor:
        """Roll the dynamics forward in latent space.

        The predictor consumes ``embeddings`` as context and then feeds its own
        predictions back as input for ``steps`` further frames. The context
        window slides, so the predictor never sees more than ``num_frames``
        frames at a time. This is the operation that a planner calls to score
        candidate action sequences.

        Args:
            embeddings:
                Context embeddings of shape ``(B, T_ctx, input_dim)``, or patch
                embeddings of shape ``(B, T_ctx, P, input_dim)``.
            action_emb:
                Action embeddings of shape ``(B, T_ctx + steps - 1, input_dim)``,
                required when the predictor is conditional and ``None`` otherwise.
                One embedding per frame, whatever shape ``embeddings`` has.
            steps: Number of frames to predict beyond the context.

        Returns:
            The predicted embeddings of shape ``(B, steps, output_dim)``, or
            ``(B, steps, P, output_dim)`` for a patch-level input.
        """
        if steps < 1:
            raise ValueError("steps must be a positive integer.")
        if steps > 1 and self.output_dim != self.input_dim:
            raise ValueError(
                "rollout feeds predictions back as input, so it requires "
                f"output_dim ({self.output_dim}) == input_dim ({self.input_dim}) "
                "when steps > 1."
            )
        num_context = embeddings.size(1)
        if self.conditional:
            if action_emb is None:
                raise ValueError(
                    "action_emb is required for a conditional predictor "
                    "(conditional=True)."
                )
            if action_emb.size(1) < num_context + steps - 1:
                raise ValueError(
                    f"action_emb must cover {num_context + steps - 1} frames, got "
                    f"{action_emb.size(1)}."
                )
        elif action_emb is not None:
            raise ValueError(
                "action_emb must be None for an unconditional predictor "
                "(conditional=False)."
            )

        frames = list(embeddings.unbind(dim=1))
        predictions = []
        for step in range(steps):
            end = num_context + step
            start = max(0, end - self.num_frames)
            context = torch.stack(frames[start:end], dim=1)
            step_actions = action_emb[:, start:end] if action_emb is not None else None
            next_frame = self(context, action_emb=step_actions)[:, -1]
            predictions.append(next_frame)
            frames.append(next_frame)
        return torch.stack(predictions, dim=1)
