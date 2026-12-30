from __future__ import annotations

import math
import os
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import DetectionResult, VideoSource
from .plugin_interface import FaceDetectionPlugin, PluginExecutionError

MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MAX_MODEL_BYTES = 10 * 1024 * 1024
MAX_INFERENCE_DIMENSION = 1280


@dataclass(frozen=True)
class FaceQuality:
    score: float
    center: tuple[float, float]


class OpenCVPlugin(FaceDetectionPlugin):
    """Choose a sharp, near-frontal YuNet face at a usable size."""

    name = "opencv"
    target_face_area = 0.18
    min_face_area = 0.025
    max_face_area = 0.45
    min_sharpness = 25.0
    max_roll_degrees = 25.0
    max_eye_asymmetry = 0.22
    max_nose_offset = 0.20
    max_mouth_asymmetry = 0.30

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        cache_dir: Path | None = None,
        detector_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_path = model_path
        self.cache_dir = cache_dir or Path.home() / ".cache" / "face" / "models"
        self.detector_factory = detector_factory

    def detect(self, video: VideoSource) -> DetectionResult:
        import cv2

        model_path = self._get_model_path()
        detector = self._create_detector(model_path, cv2)
        best: DetectionResult | None = None
        best_score = -1.0
        previous_centers: list[tuple[float, float]] = []

        for frame in video.frames():
            height, width = frame.image.shape[:2]
            scale = min(1.0, MAX_INFERENCE_DIMENSION / max(width, height))
            if scale < 1.0:
                inference_image = cv2.resize(
                    frame.image,
                    (round(width * scale), round(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                inference_image = frame.image

            inference_height, inference_width = inference_image.shape[:2]
            detector.setInputSize((inference_width, inference_height))
            _, faces = detector.detect(inference_image)
            candidates: list[tuple[float, FaceQuality]] = []
            if faces is not None:
                for face in faces:
                    face_in_source = face.astype("float64", copy=True)
                    face_in_source[:14] /= scale
                    quality = self._score_face(face_in_source, frame.image, cv2)
                    if quality is not None:
                        candidates.append((quality.score, quality))

            current_centers = [quality.center for _, quality in candidates]
            for score, quality in candidates:
                score *= 0.75 + 0.25 * self._motion_score(
                    quality.center,
                    previous_centers,
                )
                if score <= best_score:
                    continue
                best = DetectionResult(
                    frame_number=frame.number,
                    timestamp_ms=frame.timestamp_ms,
                    image=frame.image.copy(),
                )
                best_score = score
            previous_centers = current_centers

        if best is None:
            raise PluginExecutionError(
                f"{video.path}: OpenCV YuNet found no face that met the thumbnail quality criteria."
            )
        return best

    def _create_detector(self, model_path: Path, cv2: Any) -> Any:
        if self.detector_factory is not None:
            return self.detector_factory(model_path)
        face_detector_yn = getattr(cv2, "FaceDetectorYN", None)
        if face_detector_yn is None:
            raise PluginExecutionError(
                "The opencv plugin requires the OpenCV contrib package with FaceDetectorYN "
                "support. Install project dependencies with `uv sync`."
            )
        try:
            return face_detector_yn.create(
                str(model_path),
                "",
                (320, 320),
                0.6,
                0.3,
                5000,
            )
        except cv2.error as error:
            raise PluginExecutionError(
                f"Could not initialize the YuNet face detector from {model_path}: {error}"
            ) from error

    def _get_model_path(self) -> Path:
        configured_path = self.model_path
        if configured_path is None and (model_path := os.environ.get("FACE_OPENCV_MODEL")):
            configured_path = Path(model_path)
        if configured_path is not None:
            configured_path = configured_path.expanduser()
            if not configured_path.is_file():
                raise PluginExecutionError(f"OpenCV YuNet model file not found: {configured_path}")
            self._validate_model(configured_path)
            return configured_path

        model_path = self.cache_dir / MODEL_NAME
        if model_path.is_file():
            try:
                self._validate_model(model_path)
                return model_path
            except PluginExecutionError:
                model_path.unlink()

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.cache_dir,
                prefix=".yunet-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                total_bytes = 0
                with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
                    while chunk := response.read(1024 * 1024):
                        total_bytes += len(chunk)
                        if total_bytes > MAX_MODEL_BYTES:
                            raise PluginExecutionError(
                                "The downloaded YuNet model exceeded the 10 MiB limit."
                            )
                        temporary.write(chunk)
            self._validate_model(temporary_path)
            os.replace(temporary_path, model_path)
            return model_path
        except (OSError, urllib.error.URLError, TimeoutError) as error:
            raise PluginExecutionError(
                f"Could not download the OpenCV YuNet model from {MODEL_URL}: {error}. "
                "Set FACE_OPENCV_MODEL to a local YuNet ONNX model."
            ) from error
        finally:
            if "temporary_path" in locals():
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _validate_model(model_path: Path) -> None:
        try:
            if model_path.stat().st_size < 1024:
                raise PluginExecutionError(
                    f"OpenCV YuNet model is too small to be valid: {model_path}"
                )
            with model_path.open("rb") as model:
                if model.read(64).startswith(b"version https://git-lfs"):
                    raise PluginExecutionError(
                        f"OpenCV YuNet model is a Git LFS pointer, not model weights: {model_path}"
                    )
        except OSError as error:
            raise PluginExecutionError(f"Could not read OpenCV YuNet model: {error}") from error

    def _score_face(self, face: Any, image: Any, cv2: Any) -> FaceQuality | None:
        height, width = image.shape[:2]
        if len(face) < 15 or not all(math.isfinite(float(value)) for value in face[:15]):
            return None

        x, y, box_width, box_height = (float(value) for value in face[:4])
        if box_width <= 0 or box_height <= 0:
            return None
        area_fraction = box_width * box_height / (width * height)
        if (
            area_fraction < self.min_face_area
            or area_fraction > self.max_face_area
            or box_width > 0.85 * width
            or box_height > 0.85 * height
        ):
            return None

        x2, y2 = x + box_width, y + box_height
        margin_x, margin_y = 0.015 * width, 0.015 * height
        if (
            x < margin_x
            or y < margin_y
            or x2 > width - margin_x
            or y2 > height - margin_y
        ):
            return None

        landmarks = face[4:14].reshape(5, 2)
        if not (landmarks[:, 0].min() >= x and landmarks[:, 0].max() <= x2):
            return None
        if not (landmarks[:, 1].min() >= y and landmarks[:, 1].max() <= y2):
            return None

        eye_left, eye_right = sorted(landmarks[:2], key=lambda point: point[0])
        nose = landmarks[2]
        mouth_left, mouth_right = sorted(landmarks[3:5], key=lambda point: point[0])
        eye_vector = eye_right - eye_left
        eye_distance = float(math.dist(eye_left, eye_right))
        if eye_distance < 1 or abs(
            math.degrees(math.atan2(eye_vector[1], eye_vector[0]))
        ) > self.max_roll_degrees:
            return None
        eye_midpoint = (eye_left + eye_right) / 2
        eye_asymmetry = abs(
            float(math.dist(nose, eye_left)) - float(math.dist(nose, eye_right))
        ) / eye_distance
        nose_offset = abs(float(nose[0] - eye_midpoint[0])) / eye_distance
        eye_to_nose_ratio = float(nose[1] - eye_midpoint[1]) / eye_distance
        mouth_width = float(math.dist(mouth_left, mouth_right))
        if mouth_width < 1:
            return None
        mouth_asymmetry = abs(
            float(math.dist(nose, mouth_left)) - float(math.dist(nose, mouth_right))
        ) / mouth_width
        if (
            float(face[14]) < 0.6
            or eye_asymmetry > self.max_eye_asymmetry
            or nose_offset > self.max_nose_offset
            or mouth_asymmetry > self.max_mouth_asymmetry
            or not 0.2 <= eye_to_nose_ratio <= 0.9
        ):
            return None

        crop_x1 = max(0, int(x))
        crop_y1 = max(0, int(y))
        crop_x2 = min(width, math.ceil(x2))
        crop_y2 = min(height, math.ceil(y2))
        face_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if face_crop.size == 0 or min(face_crop.shape[:2]) < 24:
            return None
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness < self.min_sharpness:
            return None

        size_score = math.exp(
            -0.5 * (math.log(area_fraction / self.target_face_area) / 0.8) ** 2
        )
        sharpness_score = min(1.0, math.log1p(sharpness) / math.log1p(300.0))
        pose_score = math.exp(
            -0.5
            * (
                (eye_asymmetry / 0.12) ** 2
                + (nose_offset / 0.10) ** 2
                + (mouth_asymmetry / 0.18) ** 2
                + ((eye_to_nose_ratio - 0.48) / 0.20) ** 2
            )
        )
        score = 0.25 * size_score + 0.4 * sharpness_score + 0.35 * pose_score
        return FaceQuality(
            score=score,
            center=((x + x2) / 2 / width, (y + y2) / 2 / height),
        )

    @staticmethod
    def _motion_score(
        center: tuple[float, float],
        previous_centers: list[tuple[float, float]],
    ) -> float:
        if not previous_centers:
            return 1.0
        nearest_distance = min(
            math.dist(center, previous_center) for previous_center in previous_centers
        )
        if nearest_distance > 0.15:
            return 1.0
        return math.exp(-nearest_distance / 0.04)
