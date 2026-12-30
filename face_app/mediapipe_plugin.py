from __future__ import annotations

import math
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import DetectionResult, VideoSource
from .plugin_interface import FaceDetectionPlugin, PluginExecutionError

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MAX_MODEL_BYTES = 50 * 1024 * 1024
MAX_INFERENCE_DIMENSION = 1280

# Six stable facial landmarks, in the same order as the canonical 3D points.
POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)
POSE_MODEL_POINTS = (
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
)
REQUIRED_LANDMARKS = (1, 10, 33, 152, 168, 263, 291)


@dataclass(frozen=True)
class FaceQuality:
    score: float
    center: tuple[float, float]


class MediaPipePlugin(FaceDetectionPlugin):
    """Select the sharpest, most complete, near-frontal face at a usable size."""

    name = "mediapipe"
    target_face_area = 0.18
    min_face_area = 0.025
    max_face_area = 0.45
    min_sharpness = 25.0
    max_yaw_degrees = 30.0
    max_pitch_degrees = 25.0
    max_roll_degrees = 25.0

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        cache_dir: Path | None = None,
        landmarker_factory: Any | None = None,
        image_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self.model_path = model_path
        self.cache_dir = cache_dir or Path.home() / ".cache" / "face" / "models"
        self.landmarker_factory = landmarker_factory
        self.image_factory = image_factory

    def detect(self, video: VideoSource) -> DetectionResult:
        import cv2

        model = self._get_model_path()
        landmarker = self._create_landmarker(model)
        best: DetectionResult | None = None
        best_score = -1.0
        previous_centers: list[tuple[float, float]] = []
        previous_timestamp = -1

        try:
            for frame in video.frames():
                inference_frame = self._inference_frame(frame.image, cv2)
                rgb_frame = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
                task_image = self._task_image(rgb_frame)
                timestamp_ms = max(frame.timestamp_ms, previous_timestamp + 1)
                previous_timestamp = timestamp_ms
                result = landmarker.detect_for_video(task_image, timestamp_ms)

                current_centers: list[tuple[float, float]] = []
                frame_candidates: list[tuple[float, FaceQuality]] = []
                for landmarks in result.face_landmarks:
                    quality = self._score_face(landmarks, frame.image, cv2)
                    if quality is None:
                        continue
                    current_centers.append(quality.center)
                    motion_score = self._motion_score(quality.center, previous_centers)
                    score = quality.score * (0.75 + 0.25 * motion_score)
                    frame_candidates.append((score, quality))

                previous_centers = current_centers
                for score, quality in frame_candidates:
                    if score <= best_score:
                        continue
                    best = DetectionResult(
                        frame_number=frame.number,
                        timestamp_ms=frame.timestamp_ms,
                        image=frame.image.copy(),
                    )
                    best_score = score
        finally:
            landmarker.close()

        if best is None:
            raise PluginExecutionError(
                f"{video.path}: MediaPipe found no face that met the thumbnail quality criteria."
            )
        return best

    def _create_landmarker(self, model_path: Path) -> Any:
        if self.landmarker_factory is not None:
            return self.landmarker_factory(model_path)

        try:
            import mediapipe as mp
        except ImportError as error:
            raise PluginExecutionError(
                "The mediapipe plugin requires MediaPipe. Install project dependencies with "
                "`uv sync`."
            ) from error

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=5,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        return mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def _task_image(self, rgb_frame: Any) -> Any:
        if self.image_factory is not None:
            return self.image_factory(rgb_frame)
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    def _get_model_path(self) -> Path:
        configured_path = self.model_path
        if configured_path is None and (model_path := os.environ.get("FACE_MEDIAPIPE_MODEL")):
            configured_path = Path(model_path)
        if configured_path is not None:
            configured_path = configured_path.expanduser()
            if not configured_path.is_file():
                raise PluginExecutionError(f"MediaPipe model file not found: {configured_path}")
            self._validate_model(configured_path)
            return configured_path

        model_path = self.cache_dir / "face_landmarker_float16.task"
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
                prefix=".face-landmarker-",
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
                                "The downloaded MediaPipe model exceeded the 50 MiB limit."
                            )
                        temporary.write(chunk)
            self._validate_model(temporary_path)
            os.replace(temporary_path, model_path)
            return model_path
        except (OSError, urllib.error.URLError, TimeoutError, zipfile.BadZipFile) as error:
            raise PluginExecutionError(
                f"Could not download the MediaPipe face model from {MODEL_URL}: {error}. "
                "Set FACE_MEDIAPIPE_MODEL to a local Face Landmarker .task model file."
            ) from error
        finally:
            if "temporary_path" in locals():
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _validate_model(model_path: Path) -> None:
        try:
            if model_path.stat().st_size == 0 or not zipfile.is_zipfile(model_path):
                raise PluginExecutionError(
                    f"MediaPipe model is empty or invalid: {model_path}"
                )
        except OSError as error:
            raise PluginExecutionError(f"Could not read MediaPipe model: {error}") from error

    @staticmethod
    def _inference_frame(image: Any, cv2: Any) -> Any:
        height, width = image.shape[:2]
        longest_side = max(width, height)
        if longest_side <= MAX_INFERENCE_DIMENSION:
            return image
        scale = MAX_INFERENCE_DIMENSION / longest_side
        return cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def _optional_confidence(landmark: Any, field: str) -> float | None:
        has_field = getattr(landmark, "HasField", None)
        if callable(has_field) and not has_field(field):
            return None
        value = getattr(landmark, field, None)
        return float(value) if value is not None else None

    def _score_face(self, landmarks: Any, image: Any, cv2: Any) -> FaceQuality | None:
        height, width = image.shape[:2]
        if len(landmarks) < 300 or any(index >= len(landmarks) for index in REQUIRED_LANDMARKS):
            return None

        points = [(float(point.x), float(point.y)) for point in landmarks]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
            return None

        in_frame = sum(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in points)
        if in_frame / len(points) < 0.98:
            return None
        if any(
            not (0.0 <= points[index][0] <= 1.0 and 0.0 <= points[index][1] <= 1.0)
            for index in REQUIRED_LANDMARKS
        ):
            return None

        confidences = [
            MediaPipePlugin._optional_confidence(landmarks[index], field)
            for index in REQUIRED_LANDMARKS
            for field in ("presence", "visibility")
        ]
        known_confidences = [confidence for confidence in confidences if confidence is not None]
        if known_confidences and min(known_confidences) < 0.5:
            return None

        min_x = min(point[0] for point in points)
        max_x = max(point[0] for point in points)
        min_y = min(point[1] for point in points)
        max_y = max(point[1] for point in points)
        if min_x < 0.01 or max_x > 0.99 or min_y < 0.01 or max_y > 0.99:
            return None
        face_width = max_x - min_x
        face_height = max_y - min_y
        area_fraction = face_width * face_height
        if (
            area_fraction < self.min_face_area
            or area_fraction > self.max_face_area
            or face_width > 0.85
            or face_height > 0.85
            or face_height <= 0
        ):
            return None

        yaw, pitch, roll = self._head_pose(points, width, height, cv2)
        if (
            abs(yaw) > self.max_yaw_degrees
            or abs(pitch) > self.max_pitch_degrees
            or abs(roll) > self.max_roll_degrees
        ):
            return None

        x1 = max(0, int(min_x * width))
        y1 = max(0, int(min_y * height))
        x2 = min(width, math.ceil(max_x * width))
        y2 = min(height, math.ceil(max_y * height))
        face_crop = image[y1:y2, x1:x2]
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
                (yaw / 20.0) ** 2
                + (pitch / 18.0) ** 2
                + (roll / 20.0) ** 2
            )
        )
        completeness_score = in_frame / len(points)
        score = (
            0.25 * size_score
            + 0.35 * sharpness_score
            + 0.30 * pose_score
            + 0.10 * completeness_score
        )
        return FaceQuality(
            score=score,
            center=((min_x + max_x) / 2, (min_y + max_y) / 2),
        )

    @staticmethod
    def _head_pose(
        points: list[tuple[float, float]],
        width: int,
        height: int,
        cv2: Any,
    ) -> tuple[float, float, float]:
        import numpy as np

        image_points = np.array(
            [(points[index][0] * width, points[index][1] * height) for index in POSE_LANDMARKS],
            dtype="double",
        )
        model_points = np.array(POSE_MODEL_POINTS, dtype="double")
        focal_length = float(max(width, height))
        camera_matrix = np.array(
            [
                [focal_length, 0, width / 2],
                [0, focal_length, height / 2],
                [0, 0, 1],
            ],
            dtype="double",
        )
        success, rotation_vector, _ = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return 180.0, 180.0, 180.0
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles = cv2.RQDecomp3x3(rotation_matrix)[0]
        return float(angles[1]), float(angles[0]), float(angles[2])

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
