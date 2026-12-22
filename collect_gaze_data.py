"""Collect labeled right-eye images while the user follows a 4x4 screen grid."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from screeninfo import get_monitors

from gaze_model import GRID_COLUMNS, GRID_ROWS, grid_target
from vision import EyeCropper


def render_target_screen(
    screen_width: int, screen_height: int, row: int, column: int, cell_count: int
) -> np.ndarray:
    """Render the current collection target and instructions."""
    target_x, target_y = grid_target(row, column)
    center = (int(target_x * screen_width), int(target_y * screen_height))
    screen = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)
    cv2.circle(screen, center, 28, (255, 255, 255), -1)
    cv2.circle(screen, center, 20, (0, 0, 255), -1)
    cv2.putText(
        screen,
        f"Cell {row * GRID_COLUMNS + column + 1}/16  Images saved: {cell_count}",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (220, 220, 220),
        2,
    )
    cv2.putText(
        screen,
        "Look at the red dot and keep your head still. Press Q to stop.",
        (24, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        2,
    )
    return screen


def collect(
    camera_index: int, output_dir: Path, duration: float, interval: float, settle: float
) -> None:
    """Capture eye crops for each sequential grid target until the session ends."""
    monitors = get_monitors()
    if not monitors:
        raise RuntimeError("Could not determine display size; connect a monitor and retry")
    monitor = next((item for item in monitors if item.is_primary), monitors[0])
    screen_x, screen_y = monitor.x, monitor.y
    screen_width, screen_height = monitor.width, monitor.height

    cropper = EyeCropper()
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        cropper.close()
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    window = "Gaze data collection"
    saved = 0
    stopped = False
    session_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, screen_width, screen_height)
        cv2.moveWindow(window, screen_x, screen_y)
        screen = render_target_screen(screen_width, screen_height, 0, 0, 0)
        cv2.imshow(window, screen)
        cv2.waitKey(100)

        for row in range(GRID_ROWS):
            for column in range(GRID_COLUMNS):
                cell_dir = output_dir / f"grid_{row}_{column}"
                cell_dir.mkdir(parents=True, exist_ok=True)
                cell_count = 0
                screen = render_target_screen(screen_width, screen_height, row, column, 0)
                cv2.imshow(window, screen)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    stopped = True
                else:
                    started = time.monotonic()
                    next_save = started + settle

                    while time.monotonic() - started < duration:
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError("Webcam stopped returning frames during collection")
                        crop, _ = cropper.extract(frame)

                        now = time.monotonic()
                        if crop is not None and now >= next_save:
                            image_path = cell_dir / f"{session_id}_eye_{cell_count:05d}.png"
                            if not cv2.imwrite(str(image_path), crop):
                                raise OSError(f"Could not save eye image: {image_path}")
                            cell_count += 1
                            saved += 1
                            next_save = now + interval

                        screen = render_target_screen(
                            screen_width, screen_height, row, column, cell_count
                        )
                        cv2.imshow(window, screen)

                        key = cv2.waitKey(30) & 0xFF
                        if key in (ord("q"), 27):
                            stopped = True
                            break
                print(f"Grid cell ({row}, {column}): saved {cell_count} images")
                if stopped:
                    break
            if stopped:
                break
    finally:
        cropper.close()
        capture.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} labeled eye images in {output_dir}")
    if saved == 0:
        raise RuntimeError("No eye images were captured; check lighting, framing, and camera access")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("data/gaze_dataset"))
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds per grid target")
    parser.add_argument("--interval", type=float, default=0.1, help="Minimum seconds between saved images")
    parser.add_argument("--settle", type=float, default=0.5, help="Seconds to wait before saving each target")
    args = parser.parse_args()
    if args.duration <= 0 or args.interval <= 0 or args.settle < 0 or args.settle >= args.duration:
        parser.error("--duration and --interval must be positive, and --settle must be in [0, duration)")
    collect(args.camera, args.output, args.duration, args.interval, args.settle)


if __name__ == "__main__":
    main()
