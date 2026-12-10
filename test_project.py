import unittest

import numpy as np

from calibration import AffineCalibrator
from trial_controller import TrialController
from vision import Estimate


class CalibrationTests(unittest.TestCase):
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
    def test_default_estimate_is_invalid(self):
        estimate = Estimate()
        self.assertFalse(estimate.valid)
        self.assertIsNone(estimate.face_box)


if __name__ == "__main__":
    unittest.main()
