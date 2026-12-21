"""ETH-XGaze and 3DDFA_V2 vision estimates used by the application."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pickle
from pathlib import Path

import onnxruntime as ort
import torch
import torch.nn as nn

from eth_xgaze_resnet import resnet50


@dataclass
class Estimate:
    """Latest gaze and head-pose values plus whether a face was detected."""

    valid: bool = False
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    face_box: Optional[tuple[int, int, int, int]] = None


class OpenCVEstimator:
    """Run local face detection, ETH-XGaze gaze inference, and 3DDFA_V2 pose inference."""

    def __init__(self) -> None:
        """Load detectors, model weights, and normalization data from the project folder."""
        root = Path(__file__).resolve().parent
        self.root = root
        cascade_dir = cv2.data.haarcascades
        self.face_detector = cv2.CascadeClassifier(cascade_dir + "haarcascade_frontalface_default.xml")
        self.pose_session = ort.InferenceSession(
            str(root / "weights" / "resnet22.onnx"),
            providers=["CPUExecutionProvider"],
        )
        with open(root / "weights" / "param_mean_std_62d_120x120.pkl", "rb") as handle:
            pose_norm = pickle.load(handle)
        # 3DDFA outputs normalized parameters; these arrays restore the trained scale.
        self.pose_mean = np.asarray(pose_norm["mean"], dtype=np.float32)
        self.pose_std = np.asarray(pose_norm["std"], dtype=np.float32)
        self.face_model = np.loadtxt(str(root / "weights" / "face_model.txt"))
        self.gaze_model_device = self._device()
        self.gaze_model = GazeNetwork().to(self.gaze_model_device)
        checkpoint = torch.load(
            str(root / "ckpt" / "epoch_24_ckpt.pth.tar"),
            map_location=self._device(),
        )
        state = checkpoint["model_state"] if isinstance(checkpoint, dict) else checkpoint
        self.gaze_model.load_state_dict(state, strict=True)
        self.gaze_model.eval()

    @staticmethod
    def _device() -> torch.device:
        """Prefer Apple's Metal backend when available; otherwise use the CPU."""
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def estimate(self, frame: np.ndarray) -> Estimate:
        """Detect the largest face and return gaze/pose estimates for that face."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_detector.detectMultiScale(gray, 1.15, 5, minSize=(100, 100))
        if len(faces) == 0:
            return Estimate()
        # Haar detections are (x, y, width, height); retain corners for model crops.
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        box = (int(x), int(y), int(x + w), int(y + h))

        yaw, pitch = self._estimate_pose(frame, box)
        normalized = self._normalize_eth_face(frame, box)
        gaze_x = 0.0
        gaze_y = 0.0
        if normalized is not None:
            # Convert OpenCV's BGR image to the normalized RGB tensor used by the model.
            rgb = cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.gaze_model_device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.gaze_model_device).view(1, 3, 1, 1)
            tensor = ((tensor.to(self.gaze_model_device) - mean) / std)
            with torch.no_grad():
                pitchyaw = self.gaze_model(tensor)[0].detach().cpu().numpy()
            gaze_y = float(pitchyaw[0])
            gaze_x = float(pitchyaw[1])

        return Estimate(
            valid=True,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            yaw=float(yaw),
            pitch=float(pitch),
            face_box=(int(x), int(y), int(w), int(h)),
        )

    def _estimate_pose(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
        """Run 3DDFA on a padded face crop and convert its rotation matrix to angles."""
        left, top, right, bottom = box
        # Shift and enlarge the crop so the face and nearby head context fit the model.
        old_size = (right - left + bottom - top) / 2.0
        center_x = right - (right - left) / 2.0
        center_y = bottom - (bottom - top) / 2.0 + old_size * 0.14
        size = int(old_size * 1.58)
        sx = int(center_x - size / 2.0)
        sy = int(center_y - size / 2.0)
        ex = sx + size
        ey = sy + size
        crop = np.zeros((size, size, 3), dtype=np.uint8)
        src_x0, src_y0 = max(sx, 0), max(sy, 0)
        src_x1, src_y1 = min(ex, frame.shape[1]), min(ey, frame.shape[0])
        dst_x0, dst_y0 = src_x0 - sx, src_y0 - sy
        if src_x1 > src_x0 and src_y1 > src_y0:
            crop[dst_y0:dst_y0 + src_y1-src_y0, dst_x0:dst_x0 + src_x1-src_x0] = frame[src_y0:src_y1, src_x0:src_x1]
        crop = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_LINEAR)
        inp = crop.astype(np.float32).transpose(2, 0, 1)[np.newaxis, ...]
        inp = (inp - 127.5) / 128.0
        param = self.pose_session.run(None, {"input": inp})[0].flatten()
        param = param * self.pose_std + self.pose_mean
        # The first 12 restored parameters form a 3x4 camera projection matrix.
        P = param[:12].reshape(3, 4)
        t = P[:, 3]
        r1 = P[0:1, :3] / np.linalg.norm(P[0:1, :3])
        r2 = P[1:2, :3] / np.linalg.norm(P[1:2, :3])
        r3 = np.cross(r1, r2)
        R = np.concatenate((r1, r2, r3), axis=0)
        # Recover Euler-like angles, with a fallback near the pitch singularity.
        rx = np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
        if abs(R[2, 0]) < 0.998:
            ry = np.arctan2(R[2, 1] / np.cos(rx), R[2, 2] / np.cos(rx))
            rz = np.arctan2(R[1, 0] / np.cos(rx), R[0, 0] / np.cos(rx))
        else:
            ry = 0.0
            rz = 0.0
        yaw = float(rx * 180.0 / np.pi)
        pitch = float(ry * 180.0 / np.pi)
        return yaw, pitch

    def _normalize_eth_face(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """Approximate landmarks from the face box and warp the face to ETH-XGaze's view."""
        left, top, right, bottom = box
        w, h = frame.shape[1], frame.shape[0]
        # The Haar detector supplies a box, not landmarks, so use fixed fractional points.
        landmarks = np.array([
            [left + 0.32 * (right-left), top + 0.36 * (bottom-top)],
            [left + 0.43 * (right-left), top + 0.36 * (bottom-top)],
            [left + 0.57 * (right-left), top + 0.36 * (bottom-top)],
            [left + 0.68 * (right-left), top + 0.36 * (bottom-top)],
            [left + 0.50 * (right-left), top + 0.54 * (bottom-top)],
            [left + 0.50 * (right-left), top + 0.66 * (bottom-top)],
        ], dtype=np.float64)
        face_model = self.face_model[[20, 23, 26, 29, 15, 19], :].astype(np.float64).reshape(6, 1, 3)
        landmarks_sub = landmarks.astype(np.float64).reshape(6, 1, 2)
        camera = np.array([[max(w, h) * 1.2, 0, w / 2.0],
                           [0, max(w, h) * 1.2, h / 2.0],
                           [0, 0, 1.0]], dtype=np.float64)
        distortion = np.zeros((4, 1), dtype=np.float64)
        # Estimate head pose from the approximate landmarks to construct a frontal crop.
        success, rvec, tvec = cv2.solvePnP(face_model, landmarks_sub, camera, distortion, flags=cv2.SOLVEPNP_EPNP)
        if not success:
            return cv2.resize(frame[top:bottom, left:right], (224, 224))

        # Rotate and scale the face model into a canonical 224x224 camera view.
        hR = cv2.Rodrigues(rvec)[0]
        ht = tvec.reshape(3, 1)
        Fc = np.dot(hR, face_model.reshape(6, 3).T) + ht
        two_eye_center = np.mean(Fc[:, 0:4], axis=1).reshape(3, 1)
        nose_center = np.mean(Fc[:, 4:6], axis=1).reshape(3, 1)
        face_center = np.mean(np.concatenate((two_eye_center, nose_center), axis=1), axis=1).reshape(3, 1)
        distance = np.linalg.norm(face_center)
        z_scale = 600.0 / distance
        roi_size = (224, 224)
        camera_norm = np.array([[960.0, 0, roi_size[0] / 2],
                                [0, 960.0, roi_size[1] / 2],
                                [0, 0, 1.0]], dtype=np.float64)
        scale = np.array([[1, 0, 0], [0, 1, 0], [0, 0, z_scale]], dtype=np.float64)
        hRx = hR[:, 0]
        forward = (face_center / distance).reshape(3)
        down = np.cross(forward, hRx)
        down /= np.linalg.norm(down)
        right_vec = np.cross(down, forward)
        right_vec /= np.linalg.norm(right_vec)
        R = np.c_[right_vec, down, forward].T
        transform = camera_norm @ scale @ R @ np.linalg.inv(camera)
        return cv2.warpPerspective(frame, transform, roi_size)


class GazeNetwork(nn.Module):
    """ResNet-50 feature extractor followed by a two-value gaze-angle regressor."""

    def __init__(self) -> None:
        super().__init__()
        # The ResNet factory initializes ImageNet weights before the project checkpoint loads.
        self.gaze_network = resnet50(pretrained=False) # was false
        self.gaze_fc = nn.Sequential(nn.Linear(2048, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the predicted pitch/yaw pair for each normalized face image."""
        feature = self.gaze_network(x)
        feature = feature.view(feature.size(0), -1)
        return self.gaze_fc(feature)
