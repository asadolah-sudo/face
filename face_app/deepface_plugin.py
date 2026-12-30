from __future__ import annotations

import math
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .models import DetectionResult, VideoSource
from .plugin_interface import FaceDetectionPlugin, PluginExecutionError


@dataclass(frozen=True)
class FaceQuality:
    score: float
    center: tuple[float, float]


class DeepFacePlugin(FaceDetectionPlugin):
    """Rank DeepFace RetinaFace detections by crop quality and frontal alignment."""

    name = "deepface"
    target_face_area = 0.18
    min_face_area = 0.025
    max_face_area = 0.45
    min_detection_confidence = 0.65
    min_sharpness = 25.0
    max_roll_degrees = 25.0
    max_eye_asymmetry = 0.22
    max_nose_offset = 0.20
    max_mouth_asymmetry = 0.30
    max_inference_dimension = 1280

    def __init__(
        self,
        *,
        deepface_home: Path | None = None,
        detector_factory: Callable[[], Any] | None = None,
    ) -> None:
        configured_home = deepface_home or Path(
            os.environ.get("FACE_DEEPFACE_HOME", Path.home())
        )
        self.deepface_home = configured_home.expanduser()
        self.detector_factory = detector_factory

    def detect(self, video: VideoSource) -> DetectionResult:
        import cv2

        detector = self._create_detector()
        best: DetectionResult | None = None
        best_score = -1.0
        previous_centers: list[tuple[float, float]] = []

        try:
            for frame in video.frames():
                height, width = frame.image.shape[:2]
                scale = min(1.0, self.max_inference_dimension / max(width, height))
                if scale < 1.0:
                    inference_image = cv2.resize(
                        frame.image,
                        (round(width * scale), round(height * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    inference_image = frame.image

                detections = detector.detect_faces(inference_image)
                candidates: list[tuple[float, FaceQuality]] = []
                for face in detections:
                    quality = self._score_face(face, frame.image, scale, cv2)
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
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            raise PluginExecutionError(
                f"{video.path}: DeepFace RetinaFace detection failed: {error}"
            ) from error

        if best is None:
            raise PluginExecutionError(
                f"{video.path}: DeepFace RetinaFace found no face that met the thumbnail "
                "quality criteria."
            )
        return best

    def _create_detector(self) -> Any:
        try:
            with self._model_cache_environment():
                if self.detector_factory is not None:
                    return self.detector_factory()
                from deepface import DeepFace

                return DeepFace.build_model(model_name="retinaface", task="face_detector")
        except ImportError as error:
            raise PluginExecutionError(
                "The deepface plugin requires DeepFace. Install project dependencies with "
                "`uv sync`."
            ) from error
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            raise PluginExecutionError(
                f"Could not initialize DeepFace RetinaFace in {self.deepface_home}: {error}"
            ) from error

    @contextmanager
    def _model_cache_environment(self) -> Iterator[None]:
        settings = {
            "DEEPFACE_HOME": str(self.deepface_home),
            "DEEPFACE_BACKEND_ENGINE": "onnx",
        }
        previous = {key: os.environ.get(key) for key in settings}
        os.environ.update(settings)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def _score_face(
        self,
        face: Any,
        image: Any,
        scale: float,
        cv2: Any,
    ) -> FaceQuality | None:
        height, width = image.shape[:2]
        try:
            area = face.facial_area
            x1, y1 = float(area.x) / scale, float(area.y) / scale
            box_width, box_height = float(area.w) / scale, float(area.h) / scale
            confidence = float(face.confidence)
            landmark_values = (
                area.left_eye,
                area.right_eye,
                area.nose,
                area.mouth_left,
                area.mouth_right,
            )
            points = [
                (float(point[0]) / scale, float(point[1]) / scale)
                for point in landmark_values
            ]
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

        if (
            any(point is None for point in landmark_values)
            or not math.isfinite(confidence)
            or confidence < self.min_detection_confidence
            or not all(
                math.isfinite(value)
                for value in (x1, y1, box_width, box_height, *[v for p in points for v in p])
            )
        ):
            return None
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
        x2, y2 = x1 + box_width, y1 + box_height
        margin_x, margin_y = 0.015 * width, 0.015 * height
        if (
            x1 < margin_x
            or y1 < margin_y
            or x2 > width - margin_x
            or y2 > height - margin_y
        ):
            return None
        if any(not (x1 <= x <= x2 and y1 <= y <= y2) for x, y in points):
            return None

        eye_left, eye_right = sorted(points[:2], key=lambda point: point[0])
        nose = points[2]
        mouth_left, mouth_right = sorted(points[3:5], key=lambda point: point[0])
        eye_vector = (eye_right[0] - eye_left[0], eye_right[1] - eye_left[1])
        eye_distance = math.dist(eye_left, eye_right)
        if eye_distance < 1:
            return None
        roll = abs(math.degrees(math.atan2(eye_vector[1], eye_vector[0])))
        if roll > self.max_roll_degrees:
            return None

        eye_midpoint = (
            (eye_left[0] + eye_right[0]) / 2,
            (eye_left[1] + eye_right[1]) / 2,
        )
        eye_asymmetry = abs(
            math.dist(nose, eye_left) - math.dist(nose, eye_right)
        ) / eye_distance
        nose_offset = abs(nose[0] - eye_midpoint[0]) / eye_distance
        eye_to_nose_ratio = (nose[1] - eye_midpoint[1]) / eye_distance
        mouth_width = math.dist(mouth_left, mouth_right)
        if mouth_width < 1:
            return None
        mouth_asymmetry = abs(
            math.dist(nose, mouth_left) - math.dist(nose, mouth_right)
        ) / mouth_width
        if (
            eye_asymmetry > self.max_eye_asymmetry
            or nose_offset > self.max_nose_offset
            or mouth_asymmetry > self.max_mouth_asymmetry
            or not 0.2 <= eye_to_nose_ratio <= 0.9
        ):
            return None

        crop_x1, crop_y1 = max(0, int(x1)), max(0, int(y1))
        crop_x2, crop_y2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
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
                + (roll / 15.0) ** 2
            )
        )
        confidence_score = min(1.0, max(0.0, confidence))
        score = (
            0.20 * size_score
            + 0.35 * sharpness_score
            + 0.35 * pose_score
            + 0.10 * confidence_score
        )
        return FaceQuality(score, ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height))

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
