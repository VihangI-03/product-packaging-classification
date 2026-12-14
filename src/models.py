"""Simple 2-block and 3-block CNN models for 3 packaging classes."""

import torch
import torch.nn as nn


class TwoBlockCNN(nn.Module):
    """2-block CNN: 128x128 -> 64x64 -> 32x32."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        # Two conv + ReLU + max-pool blocks
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Pool to 1x1 per channel so classifier works cleanly
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.conv(x))
        return self.fc(x.flatten(1))


class ThreeBlockCNN(nn.Module):
    """3-block CNN: 128x128 -> 64x64 -> 32x32 -> 16x16."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        # Three conv + ReLU + max-pool blocks
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.conv(x))
        return self.fc(x.flatten(1))


if __name__ == "__main__":
    # Quick shape check with a dummy batch of 4 images (128x128 RGB)
    x = torch.randn(4, 3, 128, 128)
    for m in (TwoBlockCNN(3), ThreeBlockCNN(3)):
        print(m.__class__.__name__, "->", tuple(m(x).shape))
