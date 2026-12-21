"""Trial routing, mouse selection, and timestamped CSV logging."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from vision import Estimate


class TrialController:
    """Manage a fixed target route and append frame/event records to CSV."""

    TARGETS = [
        (350, 350), (2050, 350), (2050, 1250), (350, 1250),
        (1200, 800), (500, 800), (1900, 800), (1200, 300),
    ]

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.targets = np.array(self.TARGETS, dtype=np.float32)
        self.target_index = 0
        self.trial_number = 1
        self.started = time.monotonic()
        self.target = self.targets[self.target_index]
        self.successes = 0
        self.failed = 0
        self.pan_activation_count = 0
        self.last_pan = False
        self.init_log()

    def init_log(self) -> None:
        """Open the CSV in append mode and create its column header if needed."""
        write_header = not self.log_path.exists() or self.log_path.stat().st_size == 0
        self.log_file = self.log_path.open("a", newline="")
        self.writer = csv.writer(self.log_file)
        if write_header:
            self.writer.writerow([
                "wall_time", "trial", "target_index", "mode", "gaze_x", "gaze_y",
                "yaw", "pitch", "face_valid", "viewport_x", "viewport_y",
                "pan_active", "inference_ms", "event", "elapsed_s",
            ])
            self.log_file.flush()

    def elapsed(self) -> float:
        """Return seconds elapsed since the current target/trial timer began."""
        return time.monotonic() - self.started

    def reset(self) -> None:
        """Restart the route at target zero and record a reset event."""
        self.target_index = 0
        self.trial_number += 1
        self.started = time.monotonic()
        self.target = self.targets[self.target_index]
        self.writer.writerow([time.time(), self.trial_number, self.target_index, "", "", "", "", "",
                              "", "", "", "", "", "trial_reset", 0.0])
        self.log_file.flush()

    def next_target(self) -> None:
        """Advance cyclically to the next map target and restart its timer."""
        self.target_index = (self.target_index + 1) % len(self.targets)
        self.target = self.targets[self.target_index]
        self.started = time.monotonic()
        self.writer.writerow([time.time(), self.trial_number, self.target_index, "", "", "", "", "",
                              "", "", "", "", "", "target_next", 0.0])
        self.log_file.flush()

    def try_select(self, map_point: np.ndarray) -> bool:
        """Record a hit within 50 map pixels; otherwise record an incorrect selection."""
        if np.linalg.norm(map_point - self.target) <= 50:
            elapsed = self.elapsed()
            self.successes += 1
            self.writer.writerow([time.time(), self.trial_number, self.target_index, "", "", "", "", "",
                                  "", "", "", "", "", "success", elapsed])
            self.log_file.flush()
            self.next_target()
            return True
        self.failed += 1
        self.writer.writerow([time.time(), self.trial_number, self.target_index, "", "", "", "", "",
                              "", "", "", "", "", "incorrect_select", self.elapsed()])
        self.log_file.flush()
        return False

    def log_frame(self, mode: int, estimate: Estimate, viewport, pan_active: bool,
                  inference_ms: float) -> None:
        """Append the current model estimate, viewport, mode, and panning state."""
        if pan_active and not self.last_pan:
            self.pan_activation_count += 1
        self.last_pan = pan_active
        self.writer.writerow([
            time.time(), self.trial_number, self.target_index, mode,
            estimate.gaze_x, estimate.gaze_y, estimate.yaw, estimate.pitch,
            estimate.valid, viewport.x, viewport.y, pan_active, inference_ms,
            "frame", self.elapsed(),
        ])
