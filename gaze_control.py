"""Measure webcam gaze error against known on-screen targets."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from calibration import QuadraticCalibrator
from trial_controller import TrialController
from vision import Estimate, WebcamCNNEstimator


WINDOW = "On-Screen Gaze Accuracy"
CANVAS_WIDTH = 1440
CANVAS_HEIGHT = 810
TARGET_AREA_HEIGHT = 540
WEBCAM_SIZE = (480, 270)
PAN_WORLD_WIDTH = 2400
PAN_WORLD_HEIGHT = 1600
PAN_TRIGGER_INSIDE_PX = 10
PAN_TRIGGER_OUTSIDE_PX = 50
PAN_SPEED_PX_PER_SECOND = 420.0


def edge_pan_direction(
    point: tuple[float, float] | np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Return a pan direction when a point is within the extended edge bands."""
    px, py = float(point[0]), float(point[1])
    direction = np.zeros(2, dtype=np.float32)
    if not (
        -PAN_TRIGGER_OUTSIDE_PX <= px <= width + PAN_TRIGGER_OUTSIDE_PX
        and -PAN_TRIGGER_OUTSIDE_PX <= py <= height + PAN_TRIGGER_OUTSIDE_PX
    ):
        return direction

    if px <= PAN_TRIGGER_INSIDE_PX:
        direction[0] = -1.0
    elif px >= width - PAN_TRIGGER_INSIDE_PX:
        direction[0] = 1.0
    if py <= PAN_TRIGGER_INSIDE_PX:
        direction[1] = -1.0
    elif py >= height - PAN_TRIGGER_INSIDE_PX:
        direction[1] = 1.0
    return direction


def choose_pan_direction(
    mouse_point: tuple[float, float],
    gaze_point: Optional[np.ndarray],
    width: int,
    height: int,
) -> np.ndarray:
    """Use mouse edge input when active, otherwise fall back to gaze."""
    direction = edge_pan_direction(mouse_point, width, height)
    if np.any(direction) or gaze_point is None:
        return direction
    return edge_pan_direction(gaze_point, width, height)


class GazeAccuracyDemo:
    """Render known targets, estimate gaze, and measure on-screen target error."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = Path(args.output)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.screen_width = CANVAS_WIDTH
        self.screen_height = TARGET_AREA_HEIGHT
        self.pan_x = (PAN_WORLD_WIDTH - self.screen_width) // 2
        self.pan_y = (PAN_WORLD_HEIGHT - self.screen_height) // 2
        self.panning_mode = False
        self.last_pan_direction = np.zeros(2, dtype=np.float32)
        self.mouse_position = (self.screen_width // 2, self.screen_height // 2)
        self.calibrator = QuadraticCalibrator()
        self.estimator = WebcamCNNEstimator(args.model)
        calibration_path = self.output_dir / "cnn_calibration.npz"
        legacy_calibration = False
        if calibration_path.is_file():
            with np.load(calibration_path) as saved_calibration:
                weight = saved_calibration["weight"]
            legacy_calibration = weight.shape == (3, 2)
            try:
                self.calibrator.load_weight(weight)
            except ValueError as exc:
                raise ValueError(f"Invalid CNN calibration weights in {calibration_path}") from exc
        self.trial = TrialController(
            Path(args.trial_log), self.screen_width, self.screen_height
        )
        self.last_estimate = Estimate()
        self.last_inference_ms = 0.0
        self.last_update = 0.0
        self.new_estimate = False
        self.recording = bool(args.record)
        self.video_writer: Optional[cv2.VideoWriter] = None

        self.capture = cv2.VideoCapture(args.camera)
        if not self.capture.isOpened():
            self.estimator.close()
            raise RuntimeError(f"Could not open webcam at index {args.camera}")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.calibration_active = False
        self.calibration_index = 0
        self.calibration_start = 0.0
        self.calibration_samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.calibration_message = (
            "Loaded affine calibration; press C to recalibrate on the 5x5 grid"
            if legacy_calibration
            else ""
        )

    def gaze_screen_point(self, allow_outside: bool = False) -> Optional[np.ndarray]:
        """Map the latest valid estimate to pixels in the target area."""
        estimate = self.last_estimate
        if not estimate.valid:
            return None
        mapped = self.calibrator.map(
            np.array([estimate.gaze_x, estimate.gaze_y]), clip=not allow_outside
        )
        if mapped is None:
            mapped = np.array([estimate.gaze_x, estimate.gaze_y])
        if allow_outside:
            px = float(
                np.clip(
                    mapped[0] * self.screen_width,
                    -PAN_TRIGGER_OUTSIDE_PX,
                    self.screen_width + PAN_TRIGGER_OUTSIDE_PX,
                )
            )
            py = float(
                np.clip(
                    mapped[1] * self.screen_height,
                    -PAN_TRIGGER_OUTSIDE_PX,
                    self.screen_height + PAN_TRIGGER_OUTSIDE_PX,
                )
            )
        else:
            px = float(np.clip(mapped[0] * self.screen_width, 0, self.screen_width))
            py = float(np.clip(mapped[1] * self.screen_height, 0, self.screen_height))
        return np.array([px, py], dtype=np.float32)

    def render_map(self, frame: np.ndarray) -> None:
        """Draw all known targets, highlighting the target currently being viewed."""
        canvas = np.full(
            (self.screen_height, self.screen_width, 3), (31, 48, 39), dtype=np.uint8
        )
        grid = 120
        for x in range(0, self.screen_width, grid):
            cv2.line(canvas, (x, 0), (x, self.screen_height), (46, 68, 56), 1)
        for y in range(0, self.screen_height, grid):
            cv2.line(canvas, (0, y), (self.screen_width, y), (46, 68, 56), 1)

        gaze = self.gaze_screen_point()
        for index, target in enumerate(self.trial.targets):
            point = (int(target[0]), int(target[1]))
            active = index == self.trial.target_index
            color = (0, 220, 255) if active else (210, 190, 100)
            radius = 18 if active else 11
            cv2.circle(canvas, point, radius, (15, 20, 20), -1)
            cv2.circle(canvas, point, radius - 4, color, 3 if active else -1)
            label = f"T{index + 1}"
            cv2.putText(
                canvas,
                label,
                (point[0] + 20, point[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2 if active else 1,
            )

        if gaze is not None:
            gaze_xy = (int(gaze[0]), int(gaze[1]))
            target_xy = (int(self.trial.target[0]), int(self.trial.target[1]))
            cv2.line(canvas, target_xy, gaze_xy, (180, 180, 180), 1)
            cv2.circle(canvas, gaze_xy, 10, (255, 255, 255), 2)
            cv2.circle(canvas, gaze_xy, 3, (255, 100, 100), -1)

        cv2.putText(
            canvas,
            "KNOWN TARGETS  |  Look at the highlighted target",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 230, 230),
            1,
        )
        frame[0:self.screen_height, 0:self.screen_width] = canvas

    def render_panning_map(
        self, frame: np.ndarray, mouse_xy: tuple[int, int]
    ) -> None:
        """Render a pannable map grid and edge bands in the target viewport."""
        canvas = np.full(
            (self.screen_height, self.screen_width, 3), (31, 48, 39), dtype=np.uint8
        )
        grid = 120
        x0 = -self.pan_x % grid
        y0 = -self.pan_y % grid
        for x in range(int(x0), self.screen_width, grid):
            cv2.line(canvas, (x, 0), (x, self.screen_height), (46, 68, 56), 1)
        for y in range(int(y0), self.screen_height, grid):
            cv2.line(canvas, (0, y), (self.screen_width, y), (46, 68, 56), 1)

        landmarks = (
            (260, 260, "A"),
            (880, 340, "B"),
            (1660, 280, "C"),
            (480, 1120, "D"),
            (1880, 1240, "E"),
        )
        for world_x, world_y, label in landmarks:
            x, y = world_x - self.pan_x, world_y - self.pan_y
            if 0 <= x < self.screen_width and 0 <= y < self.screen_height:
                cv2.circle(canvas, (x, y), 22, (15, 20, 20), -1)
                cv2.circle(canvas, (x, y), 15, (210, 190, 100), 2)
                cv2.putText(
                    canvas,
                    label,
                    (x - 5, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (230, 230, 230),
                    1,
                )

        band = PAN_TRIGGER_INSIDE_PX
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (band - 1, self.screen_height - 1), (40, 40, 160), -1)
        cv2.rectangle(overlay, (self.screen_width - band, 0), (self.screen_width - 1, self.screen_height - 1), (40, 40, 160), -1)
        cv2.rectangle(overlay, (0, 0), (self.screen_width - 1, band - 1), (40, 40, 160), -1)
        cv2.rectangle(overlay, (0, self.screen_height - band), (self.screen_width - 1, self.screen_height - 1), (40, 40, 160), -1)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

        gaze = self.gaze_screen_point(allow_outside=True)
        if gaze is not None and 0 <= gaze[0] < self.screen_width and 0 <= gaze[1] < self.screen_height:
            cv2.circle(canvas, (int(gaze[0]), int(gaze[1])), 9, (255, 255, 255), 2)
            cv2.circle(canvas, (int(gaze[0]), int(gaze[1])), 3, (255, 100, 100), -1)
        mx, my = mouse_xy
        if 0 <= mx < self.screen_width and 0 <= my < self.screen_height:
            cv2.circle(canvas, (mx, my), 5, (80, 255, 80), 1)

        cv2.putText(
            canvas,
            "PANNING MODE  |  Move mouse or gaze to an edge",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 230, 230),
            1,
        )
        cv2.putText(
            canvas,
            f"Map position {self.pan_x}, {self.pan_y}",
            (18, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (190, 210, 190),
            1,
        )
        frame[0:self.screen_height, 0:self.screen_width] = canvas

    def update_panning(self, mouse_xy: tuple[int, int], dt: float) -> None:
        """Pan the map using either mouse or gaze position near a viewport edge."""
        self.last_pan_direction = choose_pan_direction(
            mouse_xy,
            self.gaze_screen_point(allow_outside=True),
            self.screen_width,
            self.screen_height,
        )
        self.pan_x = int(
            np.clip(
                self.pan_x + self.last_pan_direction[0] * PAN_SPEED_PX_PER_SECOND * dt,
                0,
                PAN_WORLD_WIDTH - self.screen_width,
            )
        )
        self.pan_y = int(
            np.clip(
                self.pan_y + self.last_pan_direction[1] * PAN_SPEED_PX_PER_SECOND * dt,
                0,
                PAN_WORLD_HEIGHT - self.screen_height,
            )
        )

    def render_webcam(self) -> np.ndarray:
        """Capture a webcam frame and periodically refresh its gaze estimate."""
        self.new_estimate = False
        ok, webcam = self.capture.read()
        if not ok:
            now = time.monotonic()
            self.last_estimate = Estimate()
            if now - self.last_update >= 1.0 / max(1.0, self.args.update_hz):
                self.last_update = now
                self.new_estimate = True
            webcam = np.zeros((WEBCAM_SIZE[1], WEBCAM_SIZE[0], 3), dtype=np.uint8)
            cv2.putText(
                webcam, "WEBCAM FAILED", (130, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 255), 2,
            )
            return webcam

        now = time.monotonic()
        if now - self.last_update >= 1.0 / max(1.0, self.args.update_hz):
            started = time.perf_counter()
            self.last_estimate = self.estimator.estimate(webcam)
            self.last_inference_ms = (time.perf_counter() - started) * 1000.0
            self.last_update = now
            self.new_estimate = True

        preview = cv2.resize(webcam, WEBCAM_SIZE)
        if self.last_estimate.face_box is not None:
            x, y, w, h = self.last_estimate.face_box
            sx = WEBCAM_SIZE[0] / webcam.shape[1]
            sy = WEBCAM_SIZE[1] / webcam.shape[0]
            cv2.rectangle(
                preview, (int(x * sx), int(y * sy)),
                (int((x + w) * sx), int((y + h) * sy)), (80, 255, 80), 2,
            )
        status = "FACE OK" if self.last_estimate.valid else "NO VALID ESTIMATE"
        color = (80, 255, 80) if self.last_estimate.valid else (80, 80, 255)
        cv2.putText(preview, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(
            preview,
            f"infer {self.last_inference_ms:.1f} ms",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        return preview

    def render_calibration(self, canvas: np.ndarray) -> None:
        """Show a 5x5 screen grid and collect valid gaze estimates."""
        if not self.calibration_active:
            return
        target_count = len(TrialController.TARGETS)
        target = np.asarray(TrialController.TARGETS[self.calibration_index])
        px = round(target[0] * self.screen_width)
        py = round(target[1] * self.screen_height)
        cv2.circle(canvas, (px, py), 16, (0, 0, 0), -1)
        cv2.circle(canvas, (px, py), 10, (255, 255, 0), -1)
        cv2.putText(
            canvas,
            f"Calibration {self.calibration_index + 1}/{target_count}: look at the yellow point",
            (18, self.screen_height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        target = np.array([px / self.screen_width, py / self.screen_height])
        calibration_settle = min(
            self.args.settle_seconds, self.args.calibration_seconds / 2
        )
        settled = time.monotonic() - self.calibration_start >= calibration_settle
        if self.new_estimate and settled and self.last_estimate.valid:
            features = np.array([self.last_estimate.gaze_x, self.last_estimate.gaze_y])
            self.calibration_samples.append((features, target))
        if time.monotonic() - self.calibration_start > self.args.calibration_seconds:
            self.calibration_index += 1
            self.calibration_start = time.monotonic()
            if self.calibration_index >= target_count:
                self.finish_calibration()

    def finish_calibration(self) -> None:
        """Fit and save a robust nonlinear mapping from calibration samples."""
        samples_by_target: dict[tuple[float, ...], list[np.ndarray]] = {}
        for gaze_point, target in self.calibration_samples:
            key = tuple(float(value) for value in target)
            samples_by_target.setdefault(key, []).append(gaze_point)
        target_count = len(TrialController.TARGETS)
        if len(samples_by_target) == target_count:
            target_points = np.asarray(sorted(samples_by_target), dtype=np.float64)
            gaze_points = np.stack(
                [
                    np.median(samples_by_target[tuple(target)], axis=0)
                    for target in target_points
                ]
            )
            self.calibrator.fit(gaze_points, target_points)
            np.savez(self.output_dir / "cnn_calibration.npz", weight=self.calibrator.weight)
            self.calibration_message = (
                f"Calibration saved ({target_count}/{target_count} targets; "
                "median gaze per target)"
            )
        else:
            self.calibration_message = (
                f"Calibration incomplete ({len(samples_by_target)}/{target_count} targets); "
                "press C to retry"
            )
        self.calibration_active = False

    def start_calibration(self) -> None:
        """Reset calibration collection and begin at the first grid point."""
        self.calibration_active = True
        self.calibration_index = 0
        self.calibration_start = time.monotonic()
        self.calibration_samples = []
        self.calibration_message = ""

    def handle_key(self, key: int) -> bool:
        """Apply keyboard controls; return False when the user requests exit."""
        if key == 27:
            return False
        if key in (ord("p"), ord("P")):
            self.panning_mode = not self.panning_mode
            self.last_pan_direction = np.zeros(2, dtype=np.float32)
            if self.panning_mode:
                self.calibration_active = False
            else:
                self.trial.begin()
                self.last_estimate = Estimate()
        elif key == ord("c") and not self.panning_mode:
            self.start_calibration()
        elif key == ord("r") and not self.panning_mode:
            self.trial.reset()
            self.last_estimate = Estimate()
        elif key == ord("n") and not self.panning_mode:
            self.trial.next_target()
            self.last_estimate = Estimate()
        elif key == ord("v"):
            self.recording = not self.recording
        return True

    def render_status(self, canvas: np.ndarray) -> None:
        """Show the active target and current on-screen error."""
        panel_x = WEBCAM_SIZE[0] + 20
        if self.panning_mode:
            cv2.putText(
                canvas,
                "PANNING MODE",
                (panel_x, 575),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (180, 255, 180),
                2,
            )
            cv2.putText(
                canvas,
                "Mouse or gaze edge panning",
                (panel_x, 605),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
            )
            cv2.putText(
                canvas,
                f"Threshold: {PAN_TRIGGER_INSIDE_PX}px inside to {PAN_TRIGGER_OUTSIDE_PX}px outside",
                (panel_x, 635),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
            )
            cv2.putText(
                canvas,
                f"Pan direction: {self.last_pan_direction[0]:+.0f}, {self.last_pan_direction[1]:+.0f}",
                (panel_x, 665),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (220, 220, 220),
                1,
            )
            cv2.putText(
                canvas,
                "P Return to accuracy  V Record  Esc Quit",
                (panel_x, 695),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
            )
            return

        target_number = self.trial.target_index + 1
        gaze = self.gaze_screen_point()
        cv2.putText(
            canvas,
            "ON-SCREEN GAZE ERROR",
            (panel_x, 575),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (180, 255, 180),
            2,
        )
        cv2.putText(
            canvas,
            (
                f"Look at T{target_number}/{len(self.trial.targets)}  |  Trial {self.trial.trial_number}  "
                f"|  Settle {max(0.0, self.args.settle_seconds - self.trial.elapsed()):.1f}s"
                if self.trial.elapsed() < self.args.settle_seconds
                else f"Look at T{target_number}/{len(self.trial.targets)}  |  Trial {self.trial.trial_number}  |  Recording"
            ),
            (panel_x, 605),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            1,
        )
        if gaze is not None:
            error = float(np.linalg.norm(gaze - self.trial.target))
            error_pct = error / float(np.hypot(self.screen_width, self.screen_height)) * 100.0
            gaze_text = f"Gaze ({gaze[0]:.0f}, {gaze[1]:.0f}) px"
            error_text = f"Current error: {error:.1f} px ({error_pct:.2f}% of field diagonal)"
        else:
            gaze_text = "Gaze unavailable"
            error_text = "Current error: --"
        cv2.putText(canvas, gaze_text, (panel_x, 635), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(canvas, error_text, (panel_x, 665), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
        cv2.putText(
            canvas,
            f"Valid samples: {self.trial.valid_samples}  Inference: {self.last_inference_ms:.1f} ms",
            (panel_x, 695),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            canvas,
            "N Next after fixation  R Reset  C Calibrate  P Pan  V Record  Esc Quit",
            (panel_x, 725),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
        )
        if self.calibration_message:
            cv2.putText(
                canvas,
                self.calibration_message,
                (panel_x, 755),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (180, 255, 180),
                1,
            )

    def run(self) -> None:
        """Run the target display, gaze estimate, and frame-logging loop."""
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(
            WINDOW,
            lambda event, x, y, _flags, _param: setattr(self, "mouse_position", (x, y))
            if event == cv2.EVENT_MOUSEMOVE
            else None,
        )
        self.trial.begin()
        clock = time.perf_counter()
        initial_canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
        self.render_map(initial_canvas)
        cv2.rectangle(
            initial_canvas,
            (WEBCAM_SIZE[0], TARGET_AREA_HEIGHT),
            (CANVAS_WIDTH, CANVAS_HEIGHT),
            (20, 20, 20),
            -1,
        )
        self.render_status(initial_canvas)
        cv2.imshow(WINDOW, initial_canvas)
        cv2.waitKey(1)
        while True:
            now = time.perf_counter()
            dt = min(0.05, now - clock)
            clock = now
            canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
            if self.panning_mode:
                self.update_panning(self.mouse_position, dt)
                self.render_panning_map(canvas, self.mouse_position)
            else:
                self.render_map(canvas)
            webcam = self.render_webcam()
            canvas[TARGET_AREA_HEIGHT:CANVAS_HEIGHT, 0:WEBCAM_SIZE[0]] = webcam
            panel_x = WEBCAM_SIZE[0]
            cv2.rectangle(
                canvas,
                (panel_x, TARGET_AREA_HEIGHT),
                (CANVAS_WIDTH, CANVAS_HEIGHT),
                (20, 20, 20),
                -1,
            )
            self.render_status(canvas)
            if not self.panning_mode:
                self.render_calibration(canvas)
            if (
                not self.panning_mode
                and self.new_estimate
                and self.trial.elapsed() >= self.args.settle_seconds
            ):
                self.trial.log_frame(
                    self.last_estimate, self.gaze_screen_point(), self.last_inference_ms
                )

            if self.recording:
                if self.video_writer is None:
                    path = self.output_dir / f"recording_{int(time.time())}.avi"
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    self.video_writer = cv2.VideoWriter(
                        str(path), fourcc, 30.0, (CANVAS_WIDTH, CANVAS_HEIGHT)
                    )
                if self.video_writer is not None:
                    self.video_writer.write(canvas)

            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if not self.handle_key(key):
                break

def build_parser() -> argparse.ArgumentParser:
    """Define camera, calibration, logging, and output options."""
    parser = argparse.ArgumentParser(description="Measure gaze error on known screen targets")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="output/gaze_cnn.pt")
    parser.add_argument("--update-hz", type=float, default=8.0)
    parser.add_argument("--calibration-seconds", type=float, default=1.0)
    parser.add_argument("--settle-seconds", type=float, default=0.5)
    parser.add_argument("--trial-log", default="data/gaze_accuracy.csv")
    parser.add_argument("--output", default="output")
    parser.add_argument("--record", action="store_true")
    return parser


def main() -> None:
    """Parse command-line options and start the interactive measurement app."""
    args = build_parser().parse_args()
    if args.update_hz <= 0 or args.calibration_seconds <= 0 or args.settle_seconds < 0:
        raise SystemExit(
            "--update-hz and --calibration-seconds must be positive; "
            "--settle-seconds must be non-negative"
        )
    demo = GazeAccuracyDemo(args)
    try:
        demo.run()
    finally:
        if not demo.trial.log_file.closed:
            demo.trial.log_file.close()
        if demo.video_writer is not None:
            demo.video_writer.release()
        demo.capture.release()
        demo.estimator.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
