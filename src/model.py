"""Stage 5: ResNet Policy Network for human chess move prediction.

Architecture (per PROJECT.md):
- Input: 18 board planes + 1 rating plane = 19 channels (19, 8, 8).
- Backbone: 6-10 residual blocks, 64-128 channels.
- Policy head: 1x1 conv -> batchnorm -> linear head -> 4168 move logits.
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoding import NUM_BOARD_PLANES, NUM_MOVE_CLASSES


@dataclass
class ModelConfig:
    """Configuration for ChessResNet policy architecture."""
    input_planes: int = NUM_BOARD_PLANES  # 18
    use_rating_plane: bool = True
    channels: int = 64                    # 64 or 128 per PROJECT.md
    num_res_blocks: int = 6               # 6-10 per PROJECT.md
    num_classes: int = NUM_MOVE_CLASSES   # 4168


class ResBlock(nn.Module):
    """Residual convolutional block with two 3x3 convs and skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class ChessResNet(nn.Module):
    """ResNet Policy Network predicting human move distributions."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config

        in_channels = config.input_planes + (1 if config.use_rating_plane else 0)

        # Initial feature extractor
        self.in_conv = nn.Conv2d(in_channels, config.channels, kernel_size=3, padding=1, bias=False)
        self.in_bn = nn.BatchNorm2d(config.channels)

        # Residual tower
        self.blocks = nn.ModuleList([
            ResBlock(config.channels) for _ in range(config.num_res_blocks)
        ])

        # Policy head
        head_channels = 32
        self.head_conv = nn.Conv2d(config.channels, head_channels, kernel_size=1, bias=False)
        self.head_bn = nn.BatchNorm2d(head_channels)
        self.fc = nn.Linear(head_channels * 8 * 8, config.num_classes)

    def forward(self, boards: torch.Tensor, ratings: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            boards: Tensor of shape (B, 18, 8, 8) float32
            ratings: Tensor of shape (B,) float32 normalized rating

        Returns:
            logits: Tensor of shape (B, 4168) float32
        """
        if self.config.use_rating_plane:
            # Expand scalar normalized rating into an (8, 8) constant plane
            rating_plane = ratings.view(-1, 1, 1, 1).expand(-1, 1, 8, 8)
            x = torch.cat([boards, rating_plane], dim=1)
        else:
            x = boards

        out = F.relu(self.in_bn(self.in_conv(x)))
        for block in self.blocks:
            out = block(out)

        out = F.relu(self.head_bn(self.head_conv(out)))
        out = out.flatten(start_dim=1)
        logits = self.fc(out)
        return logits
