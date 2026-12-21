"""Gaze-controlled edge panning demo using OpenCV."""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from calibration import AffineCalibrator
from trial_controller import TrialController
from vision import Estimate, OpenCVEstimator


WINDOW = "Gaze-Driven RTS Map"
MAP_SIZE = np.array([2400, 1600], dtype=np.int32)


@dataclass
class Viewport:
    """Top-left world coordinate and visible dimensions of the map window."""

    x: int = 700
    y: int = 400
    width: int = 960
    height: int = 540

    def clamp(self) -> None:
        """Keep the viewport inside the fixed-size world map."""
        self.x = int(np.clip(self.x, 0, MAP_SIZE[0] - self.width))
        self.y = int(np.clip(self.y, 0, MAP_SIZE[1] - self.height))

    def screen_to_map(self, px: float, py: float) -> Optional[np.ndarray]:
        """Convert a viewport-relative point into map coordinates."""
        mx = px + self.x
        my = py + self.y
        if self.x <= mx <= self.x + self.width and self.y <= my <= self.y + self.height:
            return np.array([mx, my], dtype=np.float32)
        return None


class MapDemo:
    """Own webcam inference, panning policy, rendering, calibration, and trials."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Prepare application components and initialize the default control state."""
        self.args = args
        self.output_dir = Path(args.output)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.viewport = Viewport()
        self.calibrator = AffineCalibrator()
        self.estimator = OpenCVEstimator()
        self.trial = TrialController(Path(args.trial_log))
        self.last_estimate = Estimate()
        self.last_inference_ms = 0.0
        self.last_update = 0.0
        self.fps_history = deque(maxlen=60)
        self.last_frame_time = time.perf_counter()
        self.recording = bool(args.record)
        self.video_writer: Optional[cv2.VideoWriter] = None

        self.capture = cv2.VideoCapture(args.camera)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open webcam at index {args.camera}")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.mode = 3
        self.calibration_active = False
        self.calibration_index = 0
        self.calibration_start = 0.0
        self.calibration_samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.dwell_origin: Optional[np.ndarray] = None
        self.dwell_start = 0.0
        self.activation_direction = np.array([0.0, 0.0])
        self.pose_gate_threshold = np.array([22.0, 16.0])

    def edge_direction(self, px: float, py: float) -> np.ndarray:
        """Return -1/0/+1 per axis according to which edge zones contain the point."""
        zone = self.args.edge_zone
        dx = dy = 0.0
        if px < zone:
            dx = -1.0
        elif px > self.viewport.width - zone:
            dx = 1.0
        if py < zone:
            dy = -1.0
        elif py > self.viewport.height - zone:
            dy = 1.0
        return np.array([dx, dy], dtype=np.float32)

    def gaze_screen_point(self) -> Optional[np.ndarray]:
        """Convert the latest model estimate into viewport pixel coordinates."""
        estimate = self.last_estimate
        if not estimate.valid:
            return None
        mapped = self.calibrator.map(
            np.array([estimate.gaze_x, estimate.gaze_y, estimate.yaw, estimate.pitch, 1.0])
        )
        if mapped is not None:
            # Calibration features are gaze x/y, head yaw/pitch, and a bias term.
            px = float(np.clip(mapped[0] * self.viewport.width, 0, self.viewport.width))
            py = float(np.clip(mapped[1] * self.viewport.height, 0, self.viewport.height))
            return np.array([px, py])
        px = (estimate.gaze_x + 1.0) * 0.5 * self.viewport.width
        py = (estimate.gaze_y + 1.0) * 0.5 * self.viewport.height
        return np.array([px, py])

    def pose_gate(self) -> tuple[bool, float]:
        """Report whether head pose is near calibration and a smooth speed multiplier."""
        if not self.calibrator.pose_calibrated:
            return True, 1.0
        dx = abs(self.last_estimate.yaw - self.calibrator.pose_center[0])
        dy = abs(self.last_estimate.pitch - self.calibrator.pose_center[1])
        within = dx <= self.pose_gate_threshold[0] and dy <= self.pose_gate_threshold[1]
        distance = max(dx / self.pose_gate_threshold[0], dy / self.pose_gate_threshold[1])
        return within, float(np.clip(1.0 - max(0.0, distance - 0.7) * 1.5, 0.0, 1.0))

    def pan_for_control(self, mouse_xy: tuple[int, int], dt: float) -> np.ndarray:
        """Choose a pan velocity from mouse edges or the active gaze policy.

        Mode 1 disables gaze control; mode 2 pans immediately; modes 3 and 4
        require a stable edge direction for the dwell interval before ramping speed.
        Mode 4 also blocks gaze panning when head pose leaves its calibrated range.
        """
        direction = np.zeros(2, dtype=np.float32)
        px, py = mouse_xy
        if 0 <= px < self.viewport.width and 0 <= py < self.viewport.height:
            mouse_direction = self.edge_direction(px, py)
            if np.any(mouse_direction):
                # Mouse edge scrolling takes priority in every control mode.
                return mouse_direction * 420.0

        if self.mode == 1:
            return direction

        gaze_point = self.gaze_screen_point()
        if gaze_point is None:
            self.dwell_origin = None
            return direction
        zone_point = gaze_point
        direction = self.edge_direction(float(zone_point[0]), float(zone_point[1]))

        gate_ok, gate_scale = (True, 1.0)
        if self.mode == 4:
            gate_ok, gate_scale = self.pose_gate()
            if not gate_ok:
                self.dwell_origin = None
                return direction * 0.0

        if np.any(direction):
            if self.mode == 2:
                speed = 420.0
                direction *= speed * gate_scale
            else:
                now = time.monotonic()
                if self.dwell_origin is None or not np.array_equal(direction, self.dwell_origin):
                    self.dwell_origin = direction.copy()
                    self.dwell_start = now
                dwell = now - self.dwell_start
                if dwell >= self.args.dwell:
                    # Ramp from one-quarter to full pan speed after the dwell delay.
                    ramp = np.clip((dwell - self.args.dwell) / self.args.ramp + 0.25, 0.25, 1.0)
                    direction *= 420.0 * ramp * gate_scale
                else:
                    direction *= 0.0
        else:
            self.dwell_origin = None
        return direction

    def update(self, mouse_xy: tuple[int, int], dt: float) -> None:
        """Advance the world viewport using the selected control's velocity."""
        pan = self.pan_for_control(mouse_xy, dt)
        self.activation_direction = pan
        if np.any(pan):
            self.viewport.x += int(pan[0] * dt)
            self.viewport.y += int(pan[1] * dt)
        self.viewport.clamp()

    def render_map(self, frame: np.ndarray) -> None:
        """Draw the visible map, grid, target, edge zones, and gaze marker."""
        canvas = np.zeros((self.viewport.height, self.viewport.width, 3), dtype=np.uint8)
        canvas[:] = (31, 48, 39)
        scale = 1.0

        grid = 160
        x0 = -self.viewport.x % grid
        y0 = -self.viewport.y % grid
        for x in range(int(x0), self.viewport.width, grid):
            cv2.line(canvas, (x, 0), (x, self.viewport.height), (46, 68, 56), 1)
        for y in range(int(y0), self.viewport.height, grid):
            cv2.line(canvas, (0, y), (self.viewport.width, y), (46, 68, 56), 1)

        target = self.trial.target
        tx = int(target[0] - self.viewport.x)
        ty = int(target[1] - self.viewport.y)
        if 0 <= tx < self.viewport.width and 0 <= ty < self.viewport.height:
            cv2.circle(canvas, (tx, ty), 24, (0, 0, 0), -1)
            cv2.circle(canvas, (tx, ty), 18, (50, 220, 255), 3)
            cv2.putText(canvas, "TARGET", (tx - 34, ty - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 255), 1)

        zone = self.args.edge_zone
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (zone, self.viewport.height), (40, 40, 160), -1)
        cv2.rectangle(overlay, (self.viewport.width - zone, 0), (self.viewport.width, self.viewport.height), (40, 40, 160), -1)
        cv2.rectangle(overlay, (0, 0), (self.viewport.width, zone), (40, 40, 160), -1)
        cv2.rectangle(overlay, (0, self.viewport.height - zone), (self.viewport.width, self.viewport.height), (40, 40, 160), -1)
        cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)

        gaze = self.gaze_screen_point()
        if gaze is not None:
            cv2.circle(canvas, (int(gaze[0]), int(gaze[1])), 9, (255, 255, 255), 2)
            cv2.circle(canvas, (int(gaze[0]), int(gaze[1])), 3, (255, 100, 100), -1)

        cv2.putText(canvas, f"MAP  {MAP_SIZE[0]}x{MAP_SIZE[1]}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
        cv2.putText(canvas, f"Viewport {self.viewport.x},{self.viewport.y}", (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        frame[0:self.viewport.height, 0:self.viewport.width] = canvas

    def render_webcam(self, frame: np.ndarray) -> np.ndarray:
        """Capture a webcam frame and periodically refresh its gaze/pose estimate."""
        ok, webcam = self.capture.read()
        if not ok:
            webcam = np.zeros((270, 480, 3), dtype=np.uint8)
            cv2.putText(webcam, "WEBCAM FAILED", (130, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 255), 2)
            return webcam

        now = time.monotonic()
        if now - self.last_update >= 1.0 / max(1.0, self.args.update_hz):
            # Reuse the most recent estimate between inference updates to reduce load.
            started = time.perf_counter()
            self.last_estimate = self.estimator.estimate(webcam)
            self.last_inference_ms = (time.perf_counter() - started) * 1000.0
            self.last_update = now

        preview = cv2.resize(webcam, (480, 270))
        if self.last_estimate.face_box is not None:
            x, y, w, h = self.last_estimate.face_box
            sx = 480.0 / webcam.shape[1]
            sy = 270.0 / webcam.shape[0]
            cv2.rectangle(preview, (int(x*sx), int(y*sy)), (int((x+w)*sx), int((y+h)*sy)), (80, 255, 80), 2)
        status = "FACE OK" if self.last_estimate.valid else "NO VALID ESTIMATE"
        cv2.putText(preview, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 80) if self.last_estimate.valid else (80, 80, 255), 2)
        cv2.putText(preview, f"yaw {self.last_estimate.yaw:+.1f} pitch {self.last_estimate.pitch:+.1f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(preview, f"infer {self.last_inference_ms:.1f} ms", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return preview

    def render_calibration(self, canvas: np.ndarray) -> None:
        """Show each point in a 3x3 grid and collect one valid estimate per point."""
        if not self.calibration_active:
            return
        cols, rows = 3, 3
        px = (self.calibration_index % cols) * (self.viewport.width - 120) // (cols - 1) + 60
        py = (self.calibration_index // cols) * (self.viewport.height - 120) // (rows - 1) + 60
        cv2.circle(canvas, (px, py), 16, (0, 0, 0), -1)
        cv2.circle(canvas, (px, py), 10, (255, 255, 0), -1)
        cv2.putText(canvas, "Look at the yellow point; samples collect automatically",
                    (20, self.viewport.height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if time.monotonic() - self.calibration_start > self.args.calibration_seconds:
            if self.last_estimate.valid:
                target = np.array([px / self.viewport.width, py / self.viewport.height])
                features = np.array([self.last_estimate.gaze_x, self.last_estimate.gaze_y,
                                     self.last_estimate.yaw, self.last_estimate.pitch, 1.0])
                self.calibration_samples.append((features, target))
            self.calibration_index += 1
            self.calibration_start = time.monotonic()
            if self.calibration_index >= cols * rows:
                self.finish_calibration()

    def finish_calibration(self) -> None:
        """Fit gaze-to-screen weights and save them with the mean calibration pose."""
        if len(self.calibration_samples) >= 6:
            xs = np.stack([item[0] for item in self.calibration_samples])
            ys = np.stack([item[1] for item in self.calibration_samples])
            self.calibrator.fit(xs, ys)
            poses = np.array([[e[0][2], e[0][3]] for e in self.calibration_samples])
            self.calibrator.pose_center = poses.mean(axis=0)
            self.calibrator.pose_calibrated = True
            np.savez(self.output_dir / "calibration.npz",
                     weight=self.calibrator.weight if self.calibrator.weight is not None else np.empty((0,)),
                     pose_center=self.calibrator.pose_center)
        self.calibration_active = False

    def start_calibration(self) -> None:
        """Reset calibration collection and begin at the first grid point."""
        self.calibration_active = True
        self.calibration_index = 0
        self.calibration_start = time.monotonic()
        self.calibration_samples = []

    def handle_key(self, key: int, mouse_xy: tuple[int, int]) -> bool:
        """Apply keyboard controls; return False when the user requests exit."""
        if key == 27:
            return False
        if key == ord("1"):
            self.mode = 1
        elif key == ord("2"):
            self.mode = 2
        elif key == ord("3"):
            self.mode = 3
        elif key == ord("4"):
            self.mode = 4
        elif key == ord("c"):
            self.start_calibration()
        elif key == ord("r"):
            self.trial.reset()
        elif key == ord("n"):
            self.trial.next_target()
        elif key == ord("v"):
            self.recording = not self.recording
        return True

    def status_text(self) -> str:
        """Build the short control-mode status shown in the application window."""
        names = {1: "MOUSE EDGE", 2: "DIRECT GAZE", 3: "DWELL/RAMP", 4: "DWELL/RAMP + POSE"}
        gate = ""
        if self.mode == 4:
            gate_ok, scale = self.pose_gate()
            gate = f"  gate={'OPEN' if gate_ok else 'BLOCKED'} scale={scale:.2f}"
        return f"{names[self.mode]}{gate}"

    def run(self) -> None:
        """Run the capture, render, update, logging, and input loop until exit."""
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, lambda event, x, y, _flags, _param: setattr(self, "_mouse_xy", (x, y)) if event == cv2.EVENT_MOUSEMOVE else
                             (self.trial.try_select(np.array([x + self.viewport.x, y + self.viewport.y])) if event == cv2.EVENT_LBUTTONDOWN else None))
        self._mouse_xy = (self.viewport.width // 2, self.viewport.height // 2)
        clock = time.perf_counter()

        while True:
            now = time.perf_counter()
            dt = min(0.05, now - clock)
            clock = now
            mouse_xy = getattr(self, "_mouse_xy", (self.viewport.width // 2, self.viewport.height // 2))

            canvas = np.zeros((810, 1440, 3), dtype=np.uint8)
            self.render_map(canvas)

            webcam = self.render_webcam(canvas)
            canvas[540:810, 0:480] = webcam

            px = int(self.viewport.width)
            cv2.rectangle(canvas, (px, 540), (1440, 810), (20, 20, 20), -1)
            cv2.putText(canvas, self.status_text(), (px + 20, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 255, 180), 2)
            cv2.putText(canvas, f"Trial {self.trial.trial_number}  Target {self.trial.target_index}/{len(self.trial.targets)-1}", (px + 20, 605),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            cv2.putText(canvas, f"Gaze  x={self.last_estimate.gaze_x:+.2f} y={self.last_estimate.gaze_y:+.2f}", (px + 20, 635),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            cv2.putText(canvas, f"Pose  yaw={self.last_estimate.yaw:+.1f} pitch={self.last_estimate.pitch:+.1f}", (px + 20, 660),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            cv2.putText(canvas, "1 Mouse  2 Direct  3 Dwell  4 Gate", (px + 20, 690), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            cv2.putText(canvas, "C Calibrate  R Reset  N Next  V Record  Esc Quit", (px + 20, 715),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            cv2.putText(canvas, f"Elapsed {self.trial.elapsed():.1f}s  Inference {self.last_inference_ms:.1f}ms",
                        (px + 20, 740), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

            self.render_calibration(canvas)
            self.update(mouse_xy, dt)
            # Log one row per displayed frame, including the latest (possibly reused) estimate.
            self.trial.log_frame(self.mode, self.last_estimate, self.viewport, bool(np.any(self.activation_direction)), self.last_inference_ms)

            if self.recording:
                if self.video_writer is None:
                    path = self.output_dir / f"recording_{int(time.time())}.avi"
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    self.video_writer = cv2.VideoWriter(str(path), fourcc, 30.0, (1440, 810))
                if self.video_writer is not None:
                    self.video_writer.write(canvas)

            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if not self.handle_key(key, mouse_xy):
                break

        if self.video_writer is not None:
            self.video_writer.release()
        self.capture.release()
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options for camera, control timing, logging, and output."""
    parser = argparse.ArgumentParser(description="OpenCV gaze edge-panning demo")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--edge-zone", type=int, default=90)
    parser.add_argument("--dwell", type=float, default=0.35)
    parser.add_argument("--ramp", type=float, default=0.80)
    parser.add_argument("--update-hz", type=float, default=8.0)
    parser.add_argument("--calibration-seconds", type=float, default=1.0)
    parser.add_argument("--trial-log", default="data/trials.csv")
    parser.add_argument("--output", default="output")
    parser.add_argument("--record", action="store_true")
    return parser


def main() -> None:
    """Parse command-line options and start the interactive demo."""
    args = build_parser().parse_args()
    demo = MapDemo(args)
    demo.run()


if __name__ == "__main__":
    main()
