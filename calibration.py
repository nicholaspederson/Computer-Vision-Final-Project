"""Affine/ridge screen calibration for gaze estimates."""

from __future__ import annotations

from typing import Optional

import numpy as np


class AffineCalibrator:
    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge
        self.weight: Optional[np.ndarray] = None
        self.pose_center = np.array([0.0, 0.0], dtype=np.float32)
        self.pose_calibrated = False

    def fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        features = np.asarray(features, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        gram = features.T @ features
        gram += self.ridge * np.eye(features.shape[1])
        self.weight = np.linalg.solve(gram, features.T @ targets)

    def map(self, features: np.ndarray) -> Optional[np.ndarray]:
        if self.weight is None:
            return None
        result = np.asarray(features, dtype=np.float64) @ self.weight
        return np.clip(result, 0.0, 1.0)
