from __future__ import annotations

import pytest
import torch

from lightly.models.modules.world_model import predictor as predictor_module
from lightly.models.modules.world_model.predictor import (
    AdaLNZero,
    LatentDynamicsPredictor,
    PredictorBlock,
)

# The predictor requires torch>=2.0 (scaled_dot_product_attention); the package
# still supports torch>=1.10, so skip these tests where the fused kernel is
# absent rather than failing. TestFusedAttentionRequired covers the guard.
_needs_fused_attention = pytest.mark.skipif(
    not predictor_module._FUSED_ATTENTION_AVAILABLE,
    reason="requires torch>=2.0 for scaled_dot_product_attention",
)


def _predictor(**kwargs: object) -> LatentDynamicsPredictor:
    defaults: dict[str, object] = dict(
        num_frames=4,
        input_dim=16,
        hidden_dim=32,
        depth=2,
        num_heads=4,
    )
    defaults.update(kwargs)
    return LatentDynamicsPredictor(**defaults)  # type: ignore[arg-type]


@_needs_fused_attention
class TestLatentDynamicsPredictor:
    def test_forward(self) -> None:
        predictor = _predictor()
        out = predictor(torch.randn(3, 4, 16), action_emb=torch.randn(3, 4, 16))
        assert out.shape == (3, 4, 16)

    def test_forward__output_dim(self) -> None:
        predictor = _predictor(output_dim=8)
        out = predictor(torch.randn(3, 4, 16), action_emb=torch.randn(3, 4, 16))
        assert out.shape == (3, 4, 8)

    def test_forward__shorter_than_context_window(self) -> None:
        predictor = _predictor()
        out = predictor(torch.randn(3, 2, 16), action_emb=torch.randn(3, 2, 16))
        assert out.shape == (3, 2, 16)

    def test_forward__is_causal(self) -> None:
        """A change at frame t must not change the outputs before t.

        The predictor is trained first so the AdaLN-Zero gates are non-zero;
        at initialization every block is the identity and the assertions would
        hold even with a broken mask.
        """
        predictor = _trained_predictor()
        emb = torch.randn(2, 4, 16)
        action_emb = torch.randn(2, 4, 16)

        with torch.no_grad():
            out = predictor(emb, action_emb=action_emb)
            perturbed = emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(perturbed, action_emb=action_emb)

        assert torch.allclose(out[:, :2], out_perturbed[:, :2], atol=1e-5)
        assert not torch.allclose(out[:, 2], out_perturbed[:, 2], atol=1e-5)

    def test_forward__action_is_causal(self) -> None:
        """The action at frame t must not change the outputs before t."""
        torch.manual_seed(0)
        predictor = _trained_predictor()
        emb = torch.randn(2, 4, 16)
        action_emb = torch.randn(2, 4, 16)

        with torch.no_grad():
            out = predictor(emb, action_emb=action_emb)
            perturbed = action_emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(emb, action_emb=perturbed)

        assert torch.allclose(out[:, :2], out_perturbed[:, :2], atol=1e-5)
        assert not torch.allclose(out[:, 2], out_perturbed[:, 2], atol=1e-5)

    def test_forward__action_changes_prediction(self) -> None:
        predictor = _trained_predictor()
        with torch.no_grad():
            emb = torch.randn(2, 4, 16)
            out_a = predictor(emb, action_emb=torch.zeros(2, 4, 16))
            out_b = predictor(emb, action_emb=torch.ones(2, 4, 16))
        assert not torch.allclose(out_a, out_b, atol=1e-5)

    def test_forward__adaln_zero_starts_as_identity_conditioning(self) -> None:
        """At initialization the gates are zero, so the action cannot matter."""
        torch.manual_seed(0)
        predictor = _predictor().eval()
        emb = torch.randn(2, 4, 16)
        with torch.no_grad():
            out_a = predictor(emb, action_emb=torch.zeros(2, 4, 16))
            out_b = predictor(emb, action_emb=torch.ones(2, 4, 16))
        assert torch.allclose(out_a, out_b, atol=1e-6)

    def test_forward__too_many_frames(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="context window"):
            predictor(torch.randn(3, 8, 16), action_emb=torch.randn(3, 8, 16))

    def test_forward__invalid_embeddings_shape(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="embeddings must have shape"):
            predictor(torch.randn(3, 16), action_emb=torch.randn(3, 4, 16))

    def test_forward__too_many_dimensions(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="embeddings must have shape"):
            predictor(torch.randn(3, 4, 2, 2, 16), action_emb=torch.randn(3, 4, 16))

    def test_forward__mismatched_action_shape(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="action_emb must have shape"):
            predictor(torch.randn(3, 4, 16), action_emb=torch.randn(3, 2, 16))

    def test_forward__unconditional(self) -> None:
        predictor = _predictor(conditional=False)
        out = predictor(torch.randn(3, 4, 16))
        assert out.shape == (3, 4, 16)

    def test_forward__unconditional_has_no_action_parameters(self) -> None:
        predictor = _predictor(conditional=False)
        assert predictor.action_proj is None
        names = [name for name, _ in predictor.named_parameters()]
        assert not any("action_proj" in name or "adaln" in name for name in names)

    def test_forward__conditional_requires_action(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="action_emb is required"):
            predictor(torch.randn(3, 4, 16))

    def test_forward__unconditional_rejects_action(self) -> None:
        predictor = _predictor(conditional=False)
        with pytest.raises(ValueError, match="must be None"):
            predictor(torch.randn(3, 4, 16), action_emb=torch.randn(3, 4, 16))

    def test_forward__unconditional_is_causal(self) -> None:
        """The causal mask holds for the unconditional block, whose attention is
        active from initialization (no AdaLN gate to zero it out).
        """
        torch.manual_seed(0)
        predictor = _predictor(conditional=False).eval()
        emb = torch.randn(2, 4, 16)
        with torch.no_grad():
            out = predictor(emb)
            perturbed = emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(perturbed)
        assert torch.allclose(out[:, :2], out_perturbed[:, :2], atol=1e-5)
        assert not torch.allclose(out[:, 2], out_perturbed[:, 2], atol=1e-5)

    def test_forward__non_causal(self) -> None:
        """Without the causal mask, a later frame reaches the earlier outputs."""
        torch.manual_seed(0)
        predictor = _predictor(conditional=False, causal=False).eval()
        emb = torch.randn(2, 4, 16)
        with torch.no_grad():
            out = predictor(emb)
            perturbed = emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(perturbed)
        assert not torch.allclose(out[:, 0], out_perturbed[:, 0], atol=1e-5)

    def test_backward_pass__unconditional(self) -> None:
        predictor = _predictor(conditional=False)
        emb = torch.randn(3, 4, 16, requires_grad=True)
        predictor(emb).sum().backward()
        assert emb.grad is not None
        assert emb.grad.shape == emb.shape

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(num_frames=0), "num_frames must be"),
            (dict(num_patches=0), "num_patches must be"),
            (dict(num_patches=-1), "num_patches must be"),
            (dict(hidden_dim=30, num_heads=4), "divisible by num_heads"),
        ],
    )
    def test_init__invalid(self, kwargs: dict[str, object], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _predictor(**kwargs)

    def test_backward_pass(self) -> None:
        predictor = _predictor()
        emb = torch.randn(3, 4, 16, requires_grad=True)
        predictor(emb, action_emb=torch.randn(3, 4, 16)).sum().backward()
        assert emb.grad is not None
        assert emb.grad.shape == emb.shape

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(action_conditioning="adaln2"), "action_conditioning"),
            (dict(action_conditioning=None), "action_conditioning"),
        ],
    )
    def test_init__invalid_action_conditioning(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _predictor(**kwargs)


@_needs_fused_attention
class TestPatchLevelPredictor:
    """A frozen encoder such as DINOv2 keeps one token per patch."""

    def test_forward__patch_level(self) -> None:
        predictor = _predictor(num_patches=9)
        out = predictor(torch.randn(3, 4, 9, 16), action_emb=torch.randn(3, 4, 16))
        assert out.shape == (3, 4, 9, 16)

    def test_forward__patch_level_output_dim(self) -> None:
        predictor = _predictor(num_patches=9, output_dim=8)
        out = predictor(torch.randn(3, 4, 9, 16), action_emb=torch.randn(3, 4, 16))
        assert out.shape == (3, 4, 9, 8)

    def test_forward__configured_patch_count(self) -> None:
        """Each predictor learns positional embeddings sized for its num_patches."""
        for num_patches in (1, 5, 16):
            predictor = _predictor(num_patches=num_patches)
            assert predictor.pos_embed.shape == (1, 4 * num_patches, 32)
            out = predictor(
                torch.randn(2, 3, num_patches, 16), action_emb=torch.randn(2, 3, 16)
            )
            assert out.shape == (2, 3, num_patches, 16)

    def test_forward__mismatched_patch_count_raises(self) -> None:
        predictor = _predictor(num_patches=9)
        with pytest.raises(ValueError, match="patches per frame"):
            predictor(torch.randn(2, 4, 5, 16), action_emb=torch.randn(2, 4, 16))
        with pytest.raises(ValueError, match="patches per frame"):
            predictor(torch.randn(2, 4, 16), action_emb=torch.randn(2, 4, 16))

    def test_forward__rejects_4d_action_emb(self) -> None:
        predictor = _predictor(num_patches=9)
        with pytest.raises(ValueError, match="action_emb must have shape"):
            predictor(torch.randn(2, 4, 9, 16), action_emb=torch.randn(2, 4, 9, 16))

    def test_pos_embed_differs_across_patches(self) -> None:
        """Patches within the same frame receive distinct learned positional embeddings."""
        predictor = _predictor(num_patches=4, conditional=False).eval()
        identical_patches = torch.zeros(1, 2, 4, 16)
        with torch.no_grad():
            out = predictor(identical_patches)
        assert not torch.allclose(out[0, 0, 0], out[0, 0, 1], atol=1e-6)

    def test_forward__patch_level_and_frame_level_agree_with_one_patch(self) -> None:
        """One patch per frame is the frame-level case with an extra axis."""
        torch.manual_seed(0)
        predictor = _predictor().eval()
        emb = torch.randn(2, 3, 16)
        action_emb = torch.randn(2, 3, 16)
        with torch.no_grad():
            frame_out = predictor(emb, action_emb=action_emb)
            patch_out = predictor(emb[:, :, None], action_emb=action_emb)
        assert torch.allclose(frame_out, patch_out[:, :, 0], atol=1e-6)

    def test_forward__patch_level_is_causal_at_frame_granularity(self) -> None:
        """Changing a later frame must not change the patches of earlier frames."""
        predictor = _trained_predictor(num_patches=9)
        emb = torch.randn(2, 4, 9, 16)
        action_emb = torch.randn(2, 4, 16)

        with torch.no_grad():
            out = predictor(emb, action_emb=action_emb)
            perturbed = emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(perturbed, action_emb=action_emb)

        assert torch.allclose(out[:, :2], out_perturbed[:, :2], atol=1e-5)
        assert not torch.allclose(out[:, 2], out_perturbed[:, 2], atol=1e-5)

    def test_forward__patches_of_a_frame_see_each_other(self) -> None:
        """The mask is frame-level, so a patch attends to its own frame's patches."""
        predictor = _trained_predictor(num_patches=9)
        emb = torch.randn(2, 4, 9, 16)
        action_emb = torch.randn(2, 4, 16)

        with torch.no_grad():
            out = predictor(emb, action_emb=action_emb)
            perturbed = emb.clone()
            perturbed[:, 2, 0] += 10.0
            out_perturbed = predictor(perturbed, action_emb=action_emb)

        # A change in the first patch of frame 2 reaches the other patches of
        # frame 2, which a per-token causal mask would have hidden.
        assert not torch.allclose(out[:, 2, 1:], out_perturbed[:, 2, 1:], atol=1e-5)

    def test_forward__patch_level_unconditional(self) -> None:
        predictor = _predictor(num_patches=9, conditional=False)
        out = predictor(torch.randn(3, 4, 9, 16))
        assert out.shape == (3, 4, 9, 16)

    def test_forward__patch_level_non_causal(self) -> None:
        """Without the mask, a later frame reaches the earlier outputs."""
        torch.manual_seed(0)
        predictor = _predictor(num_patches=4, conditional=False, causal=False).eval()
        emb = torch.randn(2, 4, 4, 16)
        with torch.no_grad():
            out = predictor(emb)
            perturbed = emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(perturbed)
        assert not torch.allclose(out[:, 0], out_perturbed[:, 0], atol=1e-5)

    def test_backward_pass__patch_level(self) -> None:
        predictor = _predictor(num_patches=9)
        emb = torch.randn(3, 4, 9, 16, requires_grad=True)
        predictor(emb, action_emb=torch.randn(3, 4, 16)).sum().backward()
        assert emb.grad is not None
        assert emb.grad.shape == emb.shape

    def test_rollout__patch_level_adaln(self) -> None:
        predictor = _predictor(num_patches=9)
        rolled = predictor.rollout(
            torch.randn(3, 2, 9, 16), action_emb=torch.randn(3, 6, 16), steps=4
        )
        assert rolled.shape == (3, 4, 9, 16)


@_needs_fused_attention
class TestActionConditioningConcat:
    """DINO-WM concatenates the action onto every patch token."""

    def test_forward__concat(self) -> None:
        predictor = _predictor(num_patches=9, action_conditioning="concat")
        out = predictor(torch.randn(3, 4, 9, 16), action_emb=torch.randn(3, 4, 16))
        assert out.shape == (3, 4, 9, 16)

    def test_forward__concat_frame_level(self) -> None:
        predictor = _predictor(action_conditioning="concat")
        out = predictor(torch.randn(3, 4, 16), action_emb=torch.randn(3, 4, 16))
        assert out.shape == (3, 4, 16)

    def test_forward__concat_has_no_adaln_parameters(self) -> None:
        """A concatenated action needs no per-block modulation."""
        predictor = _predictor(action_conditioning="concat")
        assert predictor.action_proj is None
        names = [name for name, _ in predictor.named_parameters()]
        assert not any("adaln" in name for name in names)

    def test_forward__unconditional_ignores_action_conditioning(self) -> None:
        predictor = _predictor(
            num_patches=9, conditional=False, action_conditioning="concat"
        )
        assert predictor.action_proj is None
        assert predictor.input_proj.in_features == 16
        out = predictor(torch.randn(2, 4, 9, 16))
        assert out.shape == (2, 4, 9, 16)

    def test_forward__adaln_and_concat_differ(self) -> None:
        torch.manual_seed(0)
        emb = torch.randn(2, 4, 9, 16)
        action_emb = torch.randn(2, 4, 16)
        with torch.no_grad():
            adaln_out = _predictor(num_patches=9).eval()(emb, action_emb=action_emb)
            concat_out = _predictor(num_patches=9, action_conditioning="concat").eval()(
                emb, action_emb=action_emb
            )
        assert adaln_out.shape == concat_out.shape
        assert not torch.allclose(adaln_out, concat_out, atol=1e-5)

    def test_forward__concat_action_changes_every_patch(self) -> None:
        """The action of a frame reaches every patch token of that frame."""
        torch.manual_seed(0)
        predictor = _trained_concat_predictor(num_patches=9)
        emb = torch.randn(2, 4, 9, 16)
        action_emb = torch.randn(2, 4, 16)

        with torch.no_grad():
            out = predictor(emb, action_emb=action_emb)
            perturbed = action_emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(emb, action_emb=perturbed)

        for patch in range(emb.shape[2]):
            assert not torch.allclose(
                out[:, 2, patch], out_perturbed[:, 2, patch], atol=1e-5
            )
        assert torch.allclose(out[:, :2], out_perturbed[:, :2], atol=1e-5)

    def test_forward__concat_is_causal(self) -> None:
        predictor = _trained_concat_predictor(num_patches=9)
        emb = torch.randn(2, 4, 9, 16)
        action_emb = torch.randn(2, 4, 16)

        with torch.no_grad():
            out = predictor(emb, action_emb=action_emb)
            perturbed = emb.clone()
            perturbed[:, 2] += 10.0
            out_perturbed = predictor(perturbed, action_emb=action_emb)

        assert torch.allclose(out[:, :2], out_perturbed[:, :2], atol=1e-5)
        assert not torch.allclose(out[:, 2], out_perturbed[:, 2], atol=1e-5)

    def test_forward__concat_requires_action(self) -> None:
        predictor = _predictor(num_patches=9, action_conditioning="concat")
        with pytest.raises(ValueError, match="action_emb is required"):
            predictor(torch.randn(3, 4, 9, 16))

    def test_backward_pass__concat(self) -> None:
        predictor = _predictor(num_patches=9, action_conditioning="concat")
        emb = torch.randn(3, 4, 9, 16, requires_grad=True)
        predictor(emb, action_emb=torch.randn(3, 4, 16)).sum().backward()
        assert emb.grad is not None
        assert emb.grad.shape == emb.shape

    def test_rollout__concat(self) -> None:
        predictor = _predictor(num_patches=9, action_conditioning="concat")
        rolled = predictor.rollout(
            torch.randn(3, 2, 9, 16), action_emb=torch.randn(3, 6, 16), steps=4
        )
        assert rolled.shape == (3, 4, 9, 16)


@_needs_fused_attention
class TestRollout:
    def test_rollout(self) -> None:
        predictor = _predictor()
        rolled = predictor.rollout(
            torch.randn(3, 2, 16), action_emb=torch.randn(3, 6, 16), steps=4
        )
        assert rolled.shape == (3, 4, 16)

    def test_rollout__single_step_matches_forward(self) -> None:
        """One rollout step is the last entry of a forward pass."""
        torch.manual_seed(0)
        predictor = _predictor().eval()
        emb = torch.randn(2, 3, 16)
        action_emb = torch.randn(2, 3, 16)
        with torch.no_grad():
            rolled = predictor.rollout(emb, action_emb=action_emb, steps=1)
            forwarded = predictor(emb, action_emb=action_emb)
        assert torch.allclose(rolled[:, 0], forwarded[:, -1], atol=1e-6)

    def test_rollout__slides_context_window(self) -> None:
        """Rolling past the context window must not raise."""
        predictor = _predictor(num_frames=3)
        rolled = predictor.rollout(
            torch.randn(2, 3, 16), action_emb=torch.randn(2, 10, 16), steps=6
        )
        assert rolled.shape == (2, 6, 16)

    def test_rollout__too_few_actions(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="action_emb must cover"):
            predictor.rollout(
                torch.randn(3, 2, 16), action_emb=torch.randn(3, 2, 16), steps=4
            )

    def test_rollout__invalid_steps(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="steps must be"):
            predictor.rollout(
                torch.randn(3, 2, 16), action_emb=torch.randn(3, 6, 16), steps=0
            )

    def test_rollout__gradients_reach_the_context(self) -> None:
        predictor = _predictor()
        emb = torch.randn(3, 2, 16, requires_grad=True)
        predictor.rollout(
            emb, action_emb=torch.randn(3, 6, 16), steps=4
        ).sum().backward()
        assert emb.grad is not None
        assert not torch.allclose(emb.grad, torch.zeros_like(emb.grad))

    def test_rollout__unconditional(self) -> None:
        predictor = _predictor(conditional=False)
        rolled = predictor.rollout(torch.randn(3, 2, 16), steps=4)
        assert rolled.shape == (3, 4, 16)

    def test_rollout__conditional_requires_action(self) -> None:
        predictor = _predictor()
        with pytest.raises(ValueError, match="action_emb is required"):
            predictor.rollout(torch.randn(3, 2, 16), steps=4)

    def test_rollout__unconditional_rejects_action(self) -> None:
        predictor = _predictor(conditional=False)
        with pytest.raises(ValueError, match="must be None"):
            predictor.rollout(
                torch.randn(3, 2, 16), action_emb=torch.randn(3, 6, 16), steps=4
            )

    def test_rollout__output_dim_mismatch_raises(self) -> None:
        """Feeding predictions back needs output_dim == input_dim past one step."""
        predictor = _predictor(output_dim=8)
        with pytest.raises(ValueError, match="output_dim"):
            predictor.rollout(
                torch.randn(3, 2, 16), action_emb=torch.randn(3, 6, 16), steps=4
            )


@_needs_fused_attention
class TestPredictorBlock:
    def test_conditional_block_requires_cond(self) -> None:
        block = PredictorBlock(hidden_dim=32, num_heads=4, mlp_ratio=4.0, dropout=0.0)
        with pytest.raises(ValueError, match="cond is required"):
            block(torch.randn(2, 4, 32))

    def test_unconditional_block_runs_without_cond(self) -> None:
        block = PredictorBlock(
            hidden_dim=32, num_heads=4, mlp_ratio=4.0, dropout=0.0, conditional=False
        )
        out = block(torch.randn(2, 4, 32))
        assert out.shape == (2, 4, 32)

    def test_importable_from_modules(self) -> None:
        from lightly.models.modules import PredictorBlock as ExportedPredictorBlock

        assert ExportedPredictorBlock is PredictorBlock


class TestAdaLNZero:
    """AdaLNZero is a pure projection (no attention), so it needs no SDPA guard."""

    def test_zero_initialized(self) -> None:
        adaln = AdaLNZero(32)
        assert torch.all(adaln(torch.randn(2, 4, 32)) == 0.0)

    def test_output_shape(self) -> None:
        adaln = AdaLNZero(32)
        assert adaln(torch.randn(2, 4, 32)).shape == (2, 4, 6 * 32)

    def test_importable_from_modules(self) -> None:
        from lightly.models.modules import AdaLNZero as ExportedAdaLNZero

        assert ExportedAdaLNZero is AdaLNZero


class TestFusedAttentionRequired:
    """The package declares torch>=1.10, and the fused kernel arrives in 2.0."""

    def test_init_without_fused_attention_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(predictor_module, "_FUSED_ATTENTION_AVAILABLE", False)
        with pytest.raises(RuntimeError, match="scaled_dot_product_attention"):
            _predictor()


def _trained_predictor(*, num_patches: int = 1) -> LatentDynamicsPredictor:
    """Train briefly so the AdaLN-Zero gates leave their zero initialization.

    Until they do, the conditioning path is inactive by construction and any
    test about the effect of an action would pass for the wrong reason.
    """
    torch.manual_seed(0)
    predictor = _predictor(num_patches=num_patches)
    return _train(predictor, num_patches=num_patches)


def _trained_concat_predictor(*, num_patches: int = 1) -> LatentDynamicsPredictor:
    """Train a concat-conditioned patch-level predictor.

    Concatenated actions need no gate to leave, but the blocks are still near
    their random initialization at step zero; a few steps make the comparisons
    meaningful.
    """
    torch.manual_seed(0)
    predictor = _predictor(num_patches=num_patches, action_conditioning="concat")
    return _train(predictor, num_patches=num_patches)


def _train(
    predictor: LatentDynamicsPredictor, *, num_patches: int = 1
) -> LatentDynamicsPredictor:
    """Fit the predictor to random targets for a few steps."""
    shape = (2, 4, num_patches, 16) if num_patches > 1 else (2, 4, 16)
    emb = torch.randn(*shape)
    target = torch.randn(*shape)
    optimizer = torch.optim.SGD(predictor.parameters(), lr=0.1)
    for _ in range(5):
        loss = (
            (predictor(emb, action_emb=torch.randn(2, 4, 16)) - target).square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return predictor.eval()


@_needs_fused_attention
@pytest.mark.slow
def test_predictor__overfits_linear_dynamics() -> None:
    """The predictor must actually learn action-conditioned dynamics.

    Every other test here pins a shape, a gradient or a masking property, and
    all of them would still pass if the predictor stopped learning. This one
    fits a known linear system ``z[t + 1] = A z[t] + B a[t]`` and checks that
    the error drops far below what predicting the current frame achieves.
    """
    torch.manual_seed(0)
    dim, num_frames, batch_size = 8, 4, 64
    transition = torch.randn(dim, dim) * 0.3
    control = torch.randn(dim, dim) * 0.3

    actions = torch.randn(batch_size, num_frames, dim)
    frames = [torch.randn(batch_size, dim)]
    for t in range(num_frames - 1):
        frames.append(frames[-1] @ transition.T + actions[:, t] @ control.T)
    emb = torch.stack(frames, dim=1)

    predictor = LatentDynamicsPredictor(
        num_frames=num_frames, input_dim=dim, hidden_dim=64, depth=2, num_heads=4
    )
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=3e-3)
    for _ in range(300):
        predicted = predictor(emb[:, :-1], action_emb=actions[:, :-1])
        loss = (predicted - emb[:, 1:]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # The trivial baseline copies the current frame to the next one.
    baseline = (emb[:, :-1] - emb[:, 1:]).square().mean()
    assert loss.item() < 0.1 * baseline.item()
