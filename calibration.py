"""Map CNN gaze estimates to normalized screen coordinates."""

from __future__ import annotations

from typing import Optional

import numpy as np


class AffineCalibrator:
    """Fit a regularized linear mapping from gaze coordinates to screen points."""

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge
        self.weight: Optional[np.ndarray] = None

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


class QuadraticCalibrator:
    """Fit a smooth second-order mapping from raw gaze to normalized screen points."""

    def __init__(self, ridge: float = 1e-4) -> None:
        self.ridge = ridge
        self.weight: Optional[np.ndarray] = None

    @staticmethod
    def _design_matrix(points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim == 1:
            if points.shape != (2,):
                raise ValueError("A gaze point must contain x and y coordinates")
        elif points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Gaze points must have shape (n, 2)")
        if not np.isfinite(points).all():
            raise ValueError("Gaze points must contain only finite coordinates")
        x, y = points[..., 0], points[..., 1]
        return np.stack((x, y, x * x, x * y, y * y, np.ones_like(x)), axis=-1)

    def fit(self, gaze_points: np.ndarray, targets: np.ndarray) -> None:
        """Fit quadratic x/y corrections from paired raw and target coordinates."""
        gaze_points = np.asarray(gaze_points, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        if gaze_points.ndim != 2 or gaze_points.shape[1] != 2:
            raise ValueError("Gaze points must have shape (n, 2)")
        if targets.shape != gaze_points.shape:
            raise ValueError("Targets must have the same shape as gaze points")
        if len(gaze_points) < 6:
            raise ValueError("At least six calibration points are required")
        if not np.isfinite(targets).all():
            raise ValueError("Calibration targets must contain only finite coordinates")

        design = self._design_matrix(gaze_points)
        gram = design.T @ design
        gram += self.ridge * np.eye(design.shape[1])
        self.weight = np.linalg.solve(gram, design.T @ targets)

    def load_weight(self, weight: np.ndarray) -> None:
        """Load quadratic weights or promote a saved affine calibration."""
        weight = np.asarray(weight, dtype=np.float64)
        if weight.shape == (3, 2):
            expanded = np.zeros((6, 2), dtype=np.float64)
            expanded[:2] = weight[:2]
            expanded[5] = weight[2]
            weight = expanded
        elif weight.shape != (6, 2):
            raise ValueError("Calibration weights must have shape (3, 2) or (6, 2)")
        if not np.isfinite(weight).all():
            raise ValueError("Calibration weights must contain only finite values")
        self.weight = weight

    def map(
        self, gaze_point: np.ndarray, clip: bool = True
    ) -> Optional[np.ndarray]:
        """Map one raw normalized gaze point to a screen coordinate."""
        if self.weight is None:
            return None
        design = self._design_matrix(gaze_point)
        mapped = design @ self.weight
        return np.clip(mapped, 0.0, 1.0) if clip else mapped
