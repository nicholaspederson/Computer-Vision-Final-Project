"""Focused tests for panning priority, calibration output, and default estimates."""

import unittest
from types import SimpleNamespace

import numpy as np

from calibration import AffineCalibrator
from gaze_control import MapDemo, Viewport
from trial_controller import TrialController
from vision import Estimate


class MousePanningTests(unittest.TestCase):
    """Check that mouse edge panning remains available in mouse and gaze modes."""

    def test_mouse_edge_pans_in_mouse_and_gaze_modes(self):
        for mode in (1, 3):
            with self.subTest(mode=mode):
                demo = MapDemo.__new__(MapDemo)
                demo.args = SimpleNamespace(edge_zone=90)
                demo.viewport = Viewport()
                demo.mode = mode
                demo.last_estimate = Estimate()
                demo.activation_direction = np.zeros(2)

                initial_x = demo.viewport.x
                demo.update((demo.viewport.width - 1, demo.viewport.height // 2), 0.1)

                self.assertGreater(demo.viewport.x, initial_x)
                self.assertGreater(demo.activation_direction[0], 0)


class CalibrationTests(unittest.TestCase):
    """Check that fitted calibration maps inputs to a normalized screen point."""

    def test_affine_calibrator_round_trip(self):
        features = np.array([[0, 0, 0, 0, 1], [1, 1, 10, 10, 1],
                             [0, 1, 5, 10, 1]], dtype=np.float64)
        targets = np.array([[0, 0], [1, 1], [0, 1]], dtype=np.float64)
        calibrator = AffineCalibrator(ridge=1e-6)
        calibrator.fit(features, targets)
        mapped = calibrator.map(features[0])
        self.assertEqual(mapped.shape, (2,))
        self.assertTrue(np.all(mapped >= 0))
        self.assertTrue(np.all(mapped <= 1))


class VisionTests(unittest.TestCase):
    """Check the safe default returned when the estimator has no face result."""

    def test_default_estimate_is_invalid(self):
        estimate = Estimate()
        self.assertFalse(estimate.valid)
        self.assertIsNone(estimate.face_box)


if __name__ == "__main__":
    unittest.main()
