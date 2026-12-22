"""Focused tests for target-error measurement, calibration, and gaze inference."""

import csv
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import torch

from analysis import make_figure, summarize
from calibration import AffineCalibrator, QuadraticCalibrator
from collect_gaze_data import render_target_screen
from gaze_model import GazeCNN, grid_target
from gaze_control import (
    GazeAccuracyDemo,
    choose_pan_direction,
    edge_pan_direction,
)
from train_gaze_model import load_dataset, split_training_validation
from trial_controller import TrialController
from vision import Estimate, WebcamCNNEstimator, crop_eye_image


class KnownTargetTests(unittest.TestCase):
    """Check target rendering and pixel-error measurement."""

    def test_map_renders_every_known_target(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            trial = TrialController(Path(temporary_dir) / "accuracy.csv", 1440, 540)
            demo = GazeAccuracyDemo.__new__(GazeAccuracyDemo)
            demo.screen_width = 1440
            demo.screen_height = 540
            demo.trial = trial
            demo.last_estimate = Estimate()
            canvas = np.zeros((810, 1440, 3), dtype=np.uint8)

            demo.render_map(canvas)
            trial.log_file.close()

        self.assertEqual(len(trial.targets), 25)
        for x, y in demo.trial.targets:
            self.assertFalse(np.array_equal(canvas[int(y), int(x)], [31, 48, 39]))

    def test_gaze_coordinates_map_to_target_area_pixels(self):
        demo = GazeAccuracyDemo.__new__(GazeAccuracyDemo)
        demo.screen_width = 1440
        demo.screen_height = 540
        demo.last_estimate = Estimate(gaze_x=0.25, gaze_y=0.75, valid=True)
        demo.calibrator = QuadraticCalibrator()

        point = demo.gaze_screen_point()

        np.testing.assert_allclose(point, [360.0, 405.0])

    def test_frame_error_is_logged_in_pixels_and_summarized(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            log_path = Path(temporary_dir) / "accuracy.csv"
            trial = TrialController(log_path, width=1000, height=500)
            point = trial.target + np.array([3.0, 4.0])
            trial.log_frame(Estimate(gaze_x=0.2, gaze_y=0.2, valid=True), point, 12.0)
            trial.log_file.close()

            with log_path.open(newline="") as log_file:
                rows = list(csv.DictReader(log_file))
            summary = summarize(rows)
            chart_summary = dict(summary)
            chart_summary["per_target_median_px"] = {
                f"T{index + 1}": float(index + 1) for index in range(25)
            }
            figure_path = Path(temporary_dir) / "target_error.png"
            make_figure(chart_summary, figure_path)
            self.assertTrue(figure_path.is_file())

        self.assertEqual(summary["valid_samples"], 1)
        self.assertAlmostEqual(summary["median_error_px"], 5.0)
        self.assertAlmostEqual(
            summary["median_screen_error_pct"],
            5.0 / np.hypot(1000, 500) * 100.0,
        )
        self.assertEqual(summary["per_target_median_px"]["T1"], 5.0)

    def test_invalid_gaze_is_logged_without_error(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            log_path = Path(temporary_dir) / "accuracy.csv"
            trial = TrialController(log_path, width=1000, height=500)
            trial.log_frame(Estimate(), None, 0.0)
            trial.log_file.close()

            with log_path.open(newline="") as log_file:
                row = next(csv.DictReader(log_file))

        self.assertEqual(row["error_px"], "")
        self.assertEqual(trial.valid_samples, 0)


class PanningTests(unittest.TestCase):
    """Check panning mode selection and its inside/outside edge bands."""

    def test_edge_band_starts_inside_and_extends_outside_viewport(self):
        width, height = 1440, 540

        np.testing.assert_array_equal(
            edge_pan_direction((10, height / 2), width, height), [-1.0, 0.0]
        )
        np.testing.assert_array_equal(
            edge_pan_direction((-50, height / 2), width, height), [-1.0, 0.0]
        )
        np.testing.assert_array_equal(
            edge_pan_direction((width - 10, height / 2), width, height),
            [1.0, 0.0],
        )
        np.testing.assert_array_equal(
            edge_pan_direction((width + 50, height / 2), width, height),
            [1.0, 0.0],
        )
        np.testing.assert_array_equal(
            edge_pan_direction((-51, height / 2), width, height), [0.0, 0.0]
        )
        np.testing.assert_array_equal(
            edge_pan_direction((width + 51, height / 2), width, height),
            [0.0, 0.0],
        )

    def test_mouse_and_gaze_can_each_trigger_panning(self):
        width, height = 1440, 540
        gaze_point = np.array([width - 5, height / 2])

        gaze_direction = choose_pan_direction(
            (width // 2, height // 2), gaze_point, width, height
        )
        mouse_direction = choose_pan_direction(
            (5, height // 2), None, width, height
        )
        active_mouse_direction = choose_pan_direction(
            (5, height // 2), gaze_point, width, height
        )

        np.testing.assert_array_equal(mouse_direction, [-1.0, 0.0])
        np.testing.assert_array_equal(gaze_direction, [1.0, 0.0])
        np.testing.assert_array_equal(active_mouse_direction, [-1.0, 0.0])

    def test_panning_updates_viewport_from_mouse_and_gaze(self):
        demo = GazeAccuracyDemo.__new__(GazeAccuracyDemo)
        demo.screen_width = 1440
        demo.screen_height = 540
        demo.pan_x = 480
        demo.pan_y = 530
        demo.last_estimate = Estimate()
        demo.calibrator = QuadraticCalibrator()

        demo.update_panning((5, 270), 0.5)
        self.assertEqual(demo.pan_x, 270)

        demo.last_estimate = Estimate(gaze_x=1.0, gaze_y=0.5, valid=True)
        demo.update_panning((720, 270), 0.5)
        self.assertEqual(demo.pan_x, 480)

    def test_p_key_toggles_panning_mode_without_changing_other_controls(self):
        demo = GazeAccuracyDemo.__new__(GazeAccuracyDemo)
        demo.panning_mode = False
        demo.calibration_active = True
        demo.last_pan_direction = np.zeros(2, dtype=np.float32)
        demo.trial = Mock()
        demo.last_estimate = Estimate(gaze_x=0.1, gaze_y=0.2, valid=True)

        self.assertTrue(demo.handle_key(ord("p")))
        self.assertTrue(demo.panning_mode)
        self.assertFalse(demo.calibration_active)

        self.assertTrue(demo.handle_key(ord("p")))
        self.assertFalse(demo.panning_mode)
        demo.trial.begin.assert_called_once()
        self.assertFalse(demo.last_estimate.valid)


class CalibrationTests(unittest.TestCase):
    """Check that fitted calibration maps inputs to a normalized screen point."""

    def test_affine_calibrator_round_trip(self):
        features = np.array([[0, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float64)
        targets = np.array([[0, 0], [1, 1], [0, 1]], dtype=np.float64)
        calibrator = AffineCalibrator(ridge=1e-6)
        calibrator.fit(features, targets)
        mapped = calibrator.map(features[0])
        self.assertEqual(mapped.shape, (2,))
        self.assertTrue(np.all(mapped >= 0))
        self.assertTrue(np.all(mapped <= 1))

    def test_quadratic_calibrator_corrects_nonlinear_gaze_mapping(self):
        gaze_points = np.asarray(TrialController.TARGETS, dtype=np.float64)
        x, y = gaze_points.T
        targets = np.column_stack(
            (x + 0.08 * x * (1.0 - x), y + 0.08 * y * (1.0 - y))
        )
        calibrator = QuadraticCalibrator(ridge=0.0)
        calibrator.fit(gaze_points, targets)

        mapped = np.stack([calibrator.map(point) for point in gaze_points])

        np.testing.assert_allclose(mapped, targets, atol=1e-10)

    def test_quadratic_calibrator_loads_existing_affine_weights(self):
        weight = np.array([[0.8, 0.0], [0.0, 0.7], [0.1, 0.2]])
        calibrator = QuadraticCalibrator()
        calibrator.load_weight(weight)

        np.testing.assert_allclose(calibrator.map(np.array([0.25, 0.5])), [0.3, 0.55])

    def test_quadratic_calibrator_can_extrapolate_for_panning(self):
        calibrator = QuadraticCalibrator()
        calibrator.load_weight(np.array([[1.1, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]))

        point = np.array([1.0, 0.5])

        np.testing.assert_allclose(calibrator.map(point), [1.0, 0.5])
        np.testing.assert_allclose(calibrator.map(point, clip=False), [1.1, 0.5])

    def test_calibration_fit_uses_per_target_medians(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            demo = GazeAccuracyDemo.__new__(GazeAccuracyDemo)
            demo.calibration_samples = []
            demo.calibrator = QuadraticCalibrator(ridge=0.0)
            demo.output_dir = Path(temporary_dir)
            demo.calibration_active = True
            for target in TrialController.TARGETS:
                gaze = np.asarray(target, dtype=np.float64)
                outlier = np.array([0.0 if target[0] < 0.5 else 1.0, 1.0])
                demo.calibration_samples.extend(
                    [
                        (gaze, np.asarray(target)),
                        (gaze, np.asarray(target)),
                        (outlier, np.asarray(target)),
                    ]
                )

            demo.finish_calibration()

            np.testing.assert_allclose(
                demo.calibrator.map(np.asarray(TrialController.TARGETS[0])),
                TrialController.TARGETS[0],
                atol=1e-10,
            )
            self.assertIn("25/25 targets", demo.calibration_message)


class GazeCollectionDisplayTests(unittest.TestCase):
    """Check that the collection target is visibly rendered at its grid position."""

    def test_target_screen_draws_red_dot_at_cell_center(self):
        screen = render_target_screen(640, 480, 0, 0, 0)

        self.assertTupleEqual(tuple(screen[60, 80]), (0, 0, 255))
        self.assertFalse(
            np.array_equal(screen, render_target_screen(640, 480, 0, 1, 0))
        )
        self.assertFalse(
            np.array_equal(screen, render_target_screen(640, 480, 0, 0, 1))
        )


class VisionTests(unittest.TestCase):
    """Check webcam-CNN preprocessing, output shape, and invalid-face behavior."""

    def test_default_estimate_is_invalid(self):
        estimate = Estimate()
        self.assertFalse(estimate.valid)
        self.assertIsNone(estimate.face_box)

    def test_eye_crop_is_grayscale_256_square(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        points = [(50, 50), (70, 50), (60, 60), (55, 55)]

        crop = crop_eye_image(frame, points)

        self.assertEqual(crop.shape, (256, 256))
        self.assertEqual(crop.dtype, np.uint8)

    def test_tiny_eye_crop_is_rejected(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)

        self.assertIsNone(crop_eye_image(frame, [(10, 10), (12, 10), (11, 11)]))

    def test_cnn_returns_two_screen_coordinates(self):
        model = GazeCNN()

        prediction = model(torch.zeros((2, 1, 256, 256)))

        self.assertEqual(tuple(prediction.shape), (2, 2))

    def test_grid_target_is_normalized_cell_center(self):
        self.assertEqual(grid_target(0, 0), (0.125, 0.125))
        self.assertEqual(grid_target(3, 3), (0.875, 0.875))

    def test_dataset_loader_assigns_grid_targets(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            image = np.zeros((16, 16), dtype=np.uint8)
            for row in range(4):
                for column in range(4):
                    cell_dir = root / f"grid_{row}_{column}"
                    cell_dir.mkdir()
                    for index in range(2):
                        self.assertTrue(cv2.imwrite(str(cell_dir / f"{index}.png"), image))

            images, targets = load_dataset(root)

        self.assertEqual(tuple(images.shape), (32, 1, 256, 256))
        np.testing.assert_allclose(targets[0].numpy(), [0.125, 0.125])
        np.testing.assert_allclose(targets[-1].numpy(), [0.875, 0.875])

    def test_validation_split_holds_out_a_complete_collection_session(self):
        targets = torch.tensor(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] * 2
        )
        session_ids = ["20240101_000000_1"] * 4 + ["20240102_000000_2"] * 4

        training, validation, split_by_session = split_training_validation(
            targets, session_ids, torch.Generator().manual_seed(42)
        )

        self.assertTrue(split_by_session)
        self.assertEqual(training, [0, 1, 2, 3])
        self.assertEqual(validation, [4, 5, 6, 7])

    def test_missing_trained_model_has_collection_instructions(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            model_path = Path(temporary_dir) / "missing.pt"

            with self.assertRaisesRegex(FileNotFoundError, "collect_gaze_data.py"):
                WebcamCNNEstimator(model_path)

if __name__ == "__main__":
    unittest.main()
