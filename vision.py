"""OpenCV vision estimates and adapter points for optional recent gaze/pose models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Estimate:
    valid: bool = False
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    face_box: Optional[tuple[int, int, int, int]] = None


class OpenCVEstimator:
    """Face/eye/pupil fallback. ETH-XGaze and 3DDFA are adapter hooks only."""

    def __init__(self) -> None:
        cascade_dir = cv2.data.haarcascades
        self.face_detector = cv2.CascadeClassifier(cascade_dir + "haarcascade_frontalface_default.xml")
        self.eye_detector = cv2.CascadeClassifier(cascade_dir + "haarcascade_eye.xml")

    @staticmethod
    def pupil_centroid(eye: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        _, dark = cv2.threshold(gray, 55, 255, cv2.THRESH_BINARY_INV)
        moments = cv2.moments(dark)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            return np.array([cx, cy], dtype=np.float32)
        h, w = gray.shape
        return np.array([w * 0.5, h * 0.5], dtype=np.float32)

    def estimate(self, frame: np.ndarray) -> Estimate:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_detector.detectMultiScale(gray, 1.15, 5, minSize=(100, 100))
        if len(faces) == 0:
            return Estimate()

        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        face_gray = gray[y:y+h, x:x+w]
        eyes = self.eye_detector.detectMultiScale(face_gray, 1.12, 4, minSize=(20, 20))

        gaze_x = 0.0
        gaze_y = 0.0
        if len(eyes) >= 2:
            centers = []
            ratios = []
            for ex, ey, ew, eh in eyes[:4]:
                eye = frame[y+ey:y+ey+eh, x+ex:x+ex+ew]
                if eye.size == 0:
                    continue
                pupil = self.pupil_centroid(eye)
                cx = np.clip((pupil[0] / ew - 0.5) * 2.0, -1.0, 1.0)
                cy = np.clip((pupil[1] / eh - 0.5) * 2.0, -1.0, 1.0)
                ratios.append([cx, cy])
                centers.append([ex + ew * 0.5, ey + eh * 0.5])
            if ratios:
                gaze_x = float(np.mean([r[0] for r in ratios]))
                gaze_y = float(np.mean([r[1] for r in ratios]))

        frame_w = frame.shape[1]
        face_center_x = (x + w * 0.5) / frame_w
        yaw = (face_center_x - 0.5) * 70.0
        face_center_y = (y + h * 0.5) / frame.shape[0]
        pitch = (0.5 - face_center_y) * 45.0
        return Estimate(
            valid=True,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            yaw=float(yaw),
            pitch=float(pitch),
            face_box=(int(x), int(y), int(w), int(h)),
        )
