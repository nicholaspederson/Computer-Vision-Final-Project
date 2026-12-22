"""Model and shared constants for webcam-CNN gaze estimation."""

from __future__ import annotations

import torch
from torch import nn


IMAGE_SIZE = 256
GRID_ROWS = 4
GRID_COLUMNS = 4


def grid_target(row: int, column: int) -> tuple[float, float]:
    """Return the normalized center coordinate for a row-major calibration cell."""
    if not 0 <= row < GRID_ROWS or not 0 <= column < GRID_COLUMNS:
        raise ValueError("Grid row and column must be between 0 and 3")
    return (
        (column + 0.5) / GRID_COLUMNS,
        (row + 0.5) / GRID_ROWS,
    )


class GazeCNN(nn.Module):
    """Shallow grayscale CNN regressing normalized screen coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Return unclipped normalized (x, y) predictions for each eye image."""
        return self.regressor(self.features(image))
