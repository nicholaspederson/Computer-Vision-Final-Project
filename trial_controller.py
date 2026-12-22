"""Known on-screen targets and gaze-error logging."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Optional

import numpy as np

from vision import Estimate


TARGET_POSITIONS = (0.04, 0.27, 0.50, 0.73, 0.96)


class TrialController:
    """Track a sequence of visible targets and log gaze error for each frame."""

    TARGETS = tuple(
        (x, y) for y in TARGET_POSITIONS for x in TARGET_POSITIONS
    )
    COLUMNS = (
        "wall_time", "trial", "fixation", "target_index", "target_x_px", "target_y_px",
        "gaze_x", "gaze_y", "gaze_screen_x_px", "gaze_screen_y_px",
        "face_valid", "error_px", "error_screen_pct", "inference_ms",
        "event", "elapsed_s",
    )

    def __init__(self, log_path: Path, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Target area dimensions must be positive")
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.targets = np.array(
            [(round(x * width), round(y * height)) for x, y in self.TARGETS],
            dtype=np.float32,
        )
        self.target_index = 0
        self.trial_number = 1
        self.fixation = 1
        self.started = time.monotonic()
        self.target = self.targets[self.target_index]
        self.valid_samples = 0
        write_header = not self.log_path.exists() or self.log_path.stat().st_size == 0
        self.log_file = self.log_path.open("a", newline="")
        self.writer = csv.DictWriter(self.log_file, fieldnames=self.COLUMNS)
        if write_header:
            self.writer.writeheader()
            self.log_file.flush()

    def elapsed(self) -> float:
        """Return seconds elapsed since the current target became active."""
        return time.monotonic() - self.started

    def begin(self) -> None:
        """Start the initial target's settling interval when the task is displayed."""
        self.started = time.monotonic()
        self._log_event("target_start")

    def _log_event(self, event: str) -> None:
        self.writer.writerow({
            "wall_time": time.time(),
            "trial": self.trial_number,
            "fixation": self.fixation,
            "target_index": self.target_index,
            "target_x_px": self.target[0],
            "target_y_px": self.target[1],
            "event": event,
            "elapsed_s": self.elapsed(),
        })
        self.log_file.flush()

    def reset(self) -> None:
        """Start a new trial at the first known target."""
        self.target_index = 0
        self.trial_number += 1
        self.fixation = 1
        self.target = self.targets[self.target_index]
        self.started = time.monotonic()
        self._log_event("trial_reset")

    def next_target(self) -> None:
        """Advance cyclically to the next known target."""
        self.target_index = (self.target_index + 1) % len(self.targets)
        self.fixation += 1
        self.target = self.targets[self.target_index]
        self.started = time.monotonic()
        self._log_event("target_next")

    def log_frame(
        self,
        estimate: Estimate,
        gaze_point: Optional[np.ndarray],
        inference_ms: float,
    ) -> None:
        """Log the active target, gaze estimate, and Euclidean on-screen error."""
        error_px = None
        error_screen_pct = None
        if estimate.valid and gaze_point is not None:
            error_px = float(np.linalg.norm(gaze_point - self.target))
            error_screen_pct = error_px / float(np.hypot(self.width, self.height)) * 100.0
            self.valid_samples += 1

        self.writer.writerow({
            "wall_time": time.time(),
            "trial": self.trial_number,
            "fixation": self.fixation,
            "target_index": self.target_index,
            "target_x_px": float(self.target[0]),
            "target_y_px": float(self.target[1]),
            "gaze_x": estimate.gaze_x if estimate.valid else "",
            "gaze_y": estimate.gaze_y if estimate.valid else "",
            "gaze_screen_x_px": float(gaze_point[0]) if gaze_point is not None else "",
            "gaze_screen_y_px": float(gaze_point[1]) if gaze_point is not None else "",
            "face_valid": estimate.valid,
            "error_px": error_px if error_px is not None else "",
            "error_screen_pct": error_screen_pct if error_screen_pct is not None else "",
            "inference_ms": inference_ms,
            "event": "frame",
            "elapsed_s": self.elapsed(),
        })
        self.log_file.flush()
