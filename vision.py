"""MediaPipe eye extraction and webcam-CNN gaze inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np
import torch

from gaze_model import GazeCNN, IMAGE_SIZE


RIGHT_EYE_LANDMARKS = (
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
)


@dataclass
class Estimate:
    """Normalized screen-coordinate prediction and face-detection metadata."""

    gaze_x: float = 0.5
    gaze_y: float = 0.5
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    face_box: Optional[tuple[int, int, int, int]] = None
    valid: bool = False


def crop_eye_image(frame: np.ndarray, points: Sequence[tuple[float, float]]) -> Optional[np.ndarray]:
    """Crop, mirror, grayscale, and resize eye landmarks to the model input shape."""
    if frame.ndim not in (2, 3) or len(points) < 3:
        return None
    height, width = frame.shape[:2]
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 2 or not np.isfinite(points_array).all():
        return None

    left = max(0, int(np.floor(points_array[:, 0].min())))
    right = min(width, int(np.ceil(points_array[:, 0].max())) + 1)
    top = max(0, int(np.floor(points_array[:, 1].min())))
    bottom = min(height, int(np.ceil(points_array[:, 1].max())) + 1)
    eye_width, eye_height = right - left, bottom - top
    if eye_width < 8 or eye_height < 5:
        return None

    padding_x = max(2, int(eye_width * 0.25))
    padding_y = max(2, int(eye_height * 0.5))
    left, right = max(0, left - padding_x), min(width, right + padding_x)
    top, bottom = max(0, top - padding_y), min(height, bottom + padding_y)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    crop = cv2.flip(crop, 1)
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


class EyeCropper:
    """Find a face with MediaPipe Face Mesh and extract its right-eye image."""

    def __init__(self) -> None:
        try:
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except AttributeError as exc:
            raise RuntimeError(
                "This project requires MediaPipe 0.10.x Face Mesh; "
                "install the pinned dependencies from requirements.txt"
            ) from exc

    def extract(
        self, frame: np.ndarray
    ) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
        """Return the preprocessed eye image and face rectangle, if detected."""
        height, width = frame.shape[:2]
        result = self.mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return None, None

        landmarks = result.multi_face_landmarks[0].landmark
        face_points = np.asarray(
            [(point.x * width, point.y * height) for point in landmarks],
            dtype=np.float32,
        )
        x1 = max(0, int(np.floor(face_points[:, 0].min())))
        y1 = max(0, int(np.floor(face_points[:, 1].min())))
        x2 = min(width, int(np.ceil(face_points[:, 0].max())))
        y2 = min(height, int(np.ceil(face_points[:, 1].max())))
        face_box = (x1, y1, max(0, x2 - x1), max(0, y2 - y1))

        eye_points = [
            (landmarks[index].x * width, landmarks[index].y * height)
            for index in RIGHT_EYE_LANDMARKS
        ]
        return crop_eye_image(frame, eye_points), face_box

    def close(self) -> None:
        """Release MediaPipe's face-tracking resources."""
        self.mesh.close()


class WebcamCNNEstimator:
    """Estimate normalized screen coordinates from a MediaPipe right-eye crop."""

    def __init__(self, model_path: str | Path = "output/gaze_cnn.pt") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Trained gaze model not found: {self.model_path}. "
                "Collect eye images with collect_gaze_data.py, then train with train_gaze_model.py."
            )

        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("image_size") != IMAGE_SIZE
            or checkpoint.get("input_channels") != 1
            or checkpoint.get("target") != "normalized_screen_xy"
        ):
            raise ValueError(f"Unsupported gaze model input format in {self.model_path}")
        self.model = GazeCNN().to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.cropper = EyeCropper()

    def estimate(self, frame: np.ndarray) -> Estimate:
        """Return a model estimate or an invalid neutral result if no eye is detected."""
        eye_image, face_box = self.cropper.extract(frame)
        if eye_image is None:
            return Estimate(face_box=face_box)

        image = torch.from_numpy(eye_image.astype(np.float32) / 255.0)
        image = image.unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            prediction = self.model(image)[0].cpu().numpy()
        return Estimate(
            gaze_x=float(np.clip(prediction[0], 0.0, 1.0)),
            gaze_y=float(np.clip(prediction[1], 0.0, 1.0)),
            face_box=face_box,
            valid=True,
        )

    def close(self) -> None:
        """Release MediaPipe's face-tracking resources."""
        self.cropper.close()
