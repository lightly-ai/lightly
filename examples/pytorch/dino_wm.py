# This example requires the following dependencies to be installed:
# pip install lightly[timm]

# Note: The model and training settings do not follow the reference settings
# from the paper. The settings are chosen such that the example can easily be
# run on a small dataset with a single GPU.

# DINO-WM is a latent world model whose encoder is a frozen, pretrained DINOv2.
# The frozen CLS token loses the spatial detail that planning needs, so the
# predictor reads every patch token instead. Because the encoder is frozen it
# cannot collapse, so training is plain MSE with no regularizer.

from __future__ import annotations

import timm
import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import AdamW
from torch.utils.data import Dataset

from lightly.models.modules import ActionEncoder, LatentDynamicsPredictor


class MovingSquareTrajectories(Dataset):
    """Clips of a square that the action pushes around a canvas.

    This stands in for an offline dataset of trajectories so that the example
    runs anywhere. The next frame is fully determined by the current frame and
    the action, which is exactly the structure a world model has to discover.

    Replace this with your own recorded trajectories. Any dataset works as long
    as an item is a clip of frames of shape (T, C, H, W) and the actions of
    shape (T, action_dim) that were taken in those frames.
    """

    def __init__(
        self,
        num_clips: int = 512,
        num_frames: int = 4,
        image_size: int = 224,
        square_size: int = 24,
        max_speed: float = 16.0,
        seed: int = 0,
    ) -> None:
        self.num_clips = num_clips
        self.num_frames = num_frames
        self.image_size = image_size
        self.square_size = square_size
        self.max_speed = max_speed
        self.seed = seed
        self.max_position = image_size - square_size

    def __len__(self) -> int:
        return self.num_clips

    def _render(self, position: Tensor) -> Tensor:
        frame = torch.zeros(3, self.image_size, self.image_size)
        top, left = position.round().long().tolist()
        frame[:, top : top + self.square_size, left : left + self.square_size] = 1.0
        return frame

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        generator = torch.Generator().manual_seed(self.seed + index)
        position = torch.rand(2, generator=generator) * self.max_position
        actions = (
            torch.rand(self.num_frames, 2, generator=generator) - 0.5
        ) * self.max_speed

        frames = []
        for t in range(self.num_frames):
            frames.append(self._render(position))
            # actions[t] is the action taken at frame t, so it leads to the
            # frame at t + 1. The loss below relies on this alignment.
            position = (position + actions[t]).clamp(0, self.max_position)
        return torch.stack(frames), actions


class DinoWM(Module):
    def __init__(
        self,
        image_size: int = 224,
        action_dim: int = 2,
        num_frames: int = 4,
    ) -> None:
        super().__init__()
        # The encoder is a pretrained DINOv2 whose weights never change: that is
        # what removes the collapse risk and the need for SIGReg. timm resamples
        # the position embedding for any input size, so the frames only have to
        # be divisible by the patch size of 14.
        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        data_config = timm.data.resolve_model_data_config(self.backbone)
        self.register_buffer(
            "image_mean", torch.tensor(data_config["mean"]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor(data_config["std"]).view(1, 3, 1, 1)
        )
        embed_dim = self.backbone.embed_dim
        patch_size = self.backbone.patch_embed.patch_size[0]
        num_patches = (image_size // patch_size) ** 2
        self.action_encoder = ActionEncoder(action_dim=action_dim, output_dim=embed_dim)
        # One token per patch, with the action concatenated onto every token:
        # this is the DINO-WM conditioning the predictor supports.
        self.predictor = LatentDynamicsPredictor(
            num_frames=num_frames,
            num_patches=num_patches,
            input_dim=embed_dim,
            hidden_dim=384,
            depth=4,
            num_heads=6,
            action_conditioning="concat",
        )
        print(f"Using {num_patches} patch tokens per frame of width {embed_dim}")

    def encode(self, frames: Tensor) -> Tensor:
        """Encode frames of shape (B, T, C, H, W) into patches (B, T, P, D).

        The frozen CLS token is dropped: the predictor reads every patch token,
        because the CLS token loses the spatial detail that planning needs.
        """
        batch_size, num_steps = frames.shape[:2]
        with torch.no_grad():
            frames = (frames.flatten(0, 1) - self.image_mean) / self.image_std
            features = self.backbone.forward_features(frames)
        patches = features[:, self.backbone.num_prefix_tokens :]
        return patches.unflatten(0, (batch_size, num_steps))

    def predict(self, patches: Tensor, actions: Tensor) -> Tensor:
        """Predict the next patch embedding for every frame in the context."""
        return self.predictor(patches, action_emb=self.action_encoder(actions))


IMAGE_SIZE = 224

model = DinoWM(image_size=IMAGE_SIZE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

dataset = MovingSquareTrajectories(image_size=IMAGE_SIZE)

dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    drop_last=True,
    num_workers=0,
)

# The encoder is frozen, so only the predictor and the action encoder train.
optimizer = AdamW(
    (p for p in model.parameters() if p.requires_grad), lr=3e-4, weight_decay=0.05
)

epochs = 10
num_batches = len(dataloader)

print("Starting Training")
for epoch in range(epochs):
    total_loss = 0.0
    for frames, actions in dataloader:
        frames = frames.to(device)
        actions = actions.to(device)

        patches = model.encode(frames)
        # Teacher forcing: the predictor reads the observed patch embeddings
        # and predicts the patch embeddings one step ahead.
        predicted = model.predict(patches[:, :-1], actions[:, :-1])

        loss = (predicted - patches[:, 1:]).square().mean()
        total_loss += loss.detach().item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    avg_loss = total_loss / num_batches
    print(f"epoch: {epoch:>02}, loss: {avg_loss:.5f}")
