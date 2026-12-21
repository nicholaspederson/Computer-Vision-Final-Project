"""Map model gaze and head-pose estimates to normalized screen coordinates."""

from __future__ import annotations

from typing import Optional

import numpy as np


class AffineCalibrator:
    """Fit a regularized linear mapping from gaze/pose features to screen points."""

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge
        self.weight: Optional[np.ndarray] = None
        # The pose center is used by the optional head-motion gate in gaze_control.py.
        self.pose_center = np.array([0.0, 0.0], dtype=np.float32)
        self.pose_calibrated = False

    def fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        """Solve ridge regression; callers include a constant feature for the bias."""
        features = np.asarray(features, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        # Solve (X.T X + lambda I) W = X.T Y without explicitly inverting the matrix.
        gram = features.T @ features
        gram += self.ridge * np.eye(features.shape[1])
        self.weight = np.linalg.solve(gram, features.T @ targets)

    def map(self, features: np.ndarray) -> Optional[np.ndarray]:
        """Return a clipped [0, 1] screen point, or None until fit() has been called."""
        if self.weight is None:
            return None
        result = np.asarray(features, dtype=np.float64) @ self.weight
        return np.clip(result, 0.0, 1.0)
