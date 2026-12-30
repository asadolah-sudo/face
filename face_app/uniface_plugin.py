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


class UniFacePlugin(FaceDetectionPlugin):
    """Rank SCRFD detections using eDifFIQA quality and frontal-face checks."""

    name = "uniface"
    target_face_area = 0.18
    min_face_area = 0.025
    max_face_area = 0.45
    min_detection_confidence = 0.55
    min_quality = 0.15
    min_sharpness = 25.0
    max_roll_degrees = 25.0
    max_eye_asymmetry = 0.22
    max_nose_offset = 0.20
    max_mouth_asymmetry = 0.30

    def __init__(
        self,
        *,
        model_root: Path | None = None,
        detector_factory: Callable[[], Any] | None = None,
        quality_factory: Callable[[], Any] | None = None,
    ) -> None:
        configured_root = model_root or Path(
            os.environ.get(
                "FACE_UNIFACE_MODEL_ROOT",
                os.environ.get(
                    "UNIFACE_CACHE_DIR",
                    Path.home() / ".cache" / "face" / "uniface",
                ),
            )
        )
        self.model_root = configured_root.expanduser()
        self.detector_factory = detector_factory
        self.quality_factory = quality_factory

    def detect(self, video: VideoSource) -> DetectionResult:
        import cv2

        detector, quality_estimator = self._create_models()
        best: DetectionResult | None = None
        best_score = -1.0
        previous_centers: list[tuple[float, float]] = []

        try:
            for frame in video.frames():
                candidates: list[tuple[float, FaceQuality]] = []
                for face in detector.detect(frame.image):
                    quality = self._score_face(face, frame.image, quality_estimator, cv2)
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
                f"{video.path}: UniFace detection or quality inference failed: {error}"
            ) from error

        if best is None:
            raise PluginExecutionError(
                f"{video.path}: UniFace SCRFD found no face that met the thumbnail "
                "quality criteria."
            )
        return best

    def _create_models(self) -> tuple[Any, Any]:
        try:
            with self._model_cache_environment():
                if self.detector_factory is not None and self.quality_factory is not None:
                    detector = self.detector_factory()
                    quality_estimator = self.quality_factory()
                elif self.detector_factory is None and self.quality_factory is None:
                    from uniface.constants import EDifFIQAWeights, SCRFDWeights
                    from uniface.detection import SCRFD
                    from uniface.quality import EDifFIQA

                    detector = SCRFD(
                        model_name=SCRFDWeights.SCRFD_500M_KPS,
                        confidence_threshold=self.min_detection_confidence,
                        input_size=(640, 640),
                        providers=["CPUExecutionProvider"],
                    )
                    quality_estimator = EDifFIQA(
                        model_name=EDifFIQAWeights.T,
                        providers=["CPUExecutionProvider"],
                    )
                else:
                    raise PluginExecutionError(
                        "Provide both detector_factory and quality_factory, or neither."
                    )
            return detector, quality_estimator
        except ImportError as error:
            raise PluginExecutionError(
                "The uniface plugin requires UniFace and ONNX Runtime. "
                "Install project dependencies with `uv sync`."
            ) from error
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            raise PluginExecutionError(
                f"Could not initialize UniFace SCRFD/eDifFIQA models in {self.model_root}: {error}"
            ) from error

    @contextmanager
    def _model_cache_environment(self) -> Iterator[None]:
        key = "UNIFACE_CACHE_DIR"
        previous = os.environ.get(key)
        os.environ[key] = str(self.model_root)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous

    def _score_face(
        self,
        face: Any,
        image: Any,
        quality_estimator: Any,
        cv2: Any,
    ) -> FaceQuality | None:
        height, width = image.shape[:2]
        try:
            box = face.bbox
            landmarks = face.landmarks
            confidence = float(face.confidence)
        except (AttributeError, TypeError, ValueError):
            return None

        if (
            box is None
            or landmarks is None
            or len(box) < 4
            or len(landmarks) != 5
            or not math.isfinite(confidence)
            or confidence < self.min_detection_confidence
        ):
            return None
        try:
            x1, y1, x2, y2 = (float(value) for value in box[:4])
            points = [(float(point[0]), float(point[1])) for point in landmarks]
        except (IndexError, TypeError, ValueError):
            return None
        if not (
            all(math.isfinite(value) for value in (x1, y1, x2, y2))
            and all(math.isfinite(x) and math.isfinite(y) for x, y in points)
        ):
            return None

        box_width, box_height = x2 - x1, y2 - y1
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

        learned_quality = float(quality_estimator.predict(image, landmarks).score)
        if not math.isfinite(learned_quality) or learned_quality < self.min_quality:
            return None
        learned_quality = min(1.0, max(0.0, learned_quality))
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
        score = (
            0.25 * size_score
            + 0.30 * sharpness_score
            + 0.35 * pose_score
            + 0.10 * learned_quality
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
