from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .models import DetectionResult, VideoSource
from .plugin_interface import FaceDetectionPlugin, PluginExecutionError


@dataclass(frozen=True)
class FaceQuality:
    score: float
    center: tuple[float, float]


class PyFeatPlugin(FaceDetectionPlugin):
    """Rank Py-Feat RetinaFace detections by size, pose, sharpness, and motion."""

    name = "pyfeat"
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
    min_visible_landmarks = 60

    def __init__(self, *, detector_factory: Callable[[], Any] | None = None) -> None:
        self.detector_factory = detector_factory

    def detect(self, video: VideoSource) -> DetectionResult:
        import cv2

        detector = self._create_detector()
        import torch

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

                inference_height, inference_width = inference_image.shape[:2]
                scale_x = inference_width / width
                scale_y = inference_height / height
                rgb_image = cv2.cvtColor(inference_image, cv2.COLOR_BGR2RGB)
                tensor = torch.from_numpy(rgb_image.transpose(2, 0, 1).copy()).unsqueeze(0)
                detections = detector.detect(
                    tensor,
                    data_type="tensor",
                    batch_size=1,
                    num_workers=0,
                    progress_bar=False,
                )
                candidates: list[tuple[float, FaceQuality]] = []
                for face in self._records(detections):
                    quality = self._score_face(face, frame.image, scale_x, scale_y, cv2)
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
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, cv2.error) as error:
            raise PluginExecutionError(
                f"{video.path}: Py-Feat RetinaFace detection failed: {error}"
            ) from error

        if best is None:
            raise PluginExecutionError(
                f"{video.path}: Py-Feat RetinaFace found no face that met the thumbnail "
                "quality criteria."
            )
        return best

    @staticmethod
    def _records(detections: Any) -> list[dict[str, Any]]:
        if detections is None:
            return []
        if hasattr(detections, "to_dict"):
            return detections.to_dict(orient="records")
        return list(detections)

    def _create_detector(self) -> Any:
        try:
            if self.detector_factory is not None:
                return self.detector_factory()
            from feat.detector import Detectorv1

            return Detectorv1(
                face_model="retinaface",
                landmark_model="mobilefacenet",
                au_model=None,
                emotion_model=None,
                identity_model=None,
                gaze_model=None,
                device="cpu",
            )
        except ImportError as error:
            raise PluginExecutionError(
                "The pyfeat plugin requires Py-Feat. Install project dependencies with "
                "`uv sync`."
            ) from error
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise PluginExecutionError(
                f"Could not initialize the Py-Feat RetinaFace detector: {error}"
            ) from error

    def _score_face(
        self,
        face: dict[str, Any],
        image: Any,
        scale_x: float,
        scale_y: float,
        cv2: Any,
    ) -> FaceQuality | None:
        height, width = image.shape[:2]
        try:
            x = float(face["FaceRectX"]) / scale_x
            y = float(face["FaceRectY"]) / scale_y
            box_width = float(face["FaceRectWidth"]) / scale_x
            box_height = float(face["FaceRectHeight"]) / scale_y
            confidence = float(face["FaceScore"])
            landmarks = [
                (float(face[f"x_{index}"]) / scale_x, float(face[f"y_{index}"]) / scale_y)
                for index in range(68)
            ]
        except (KeyError, TypeError, ValueError):
            return None

        if not math.isfinite(confidence) or confidence < self.min_detection_confidence:
            return None
        if not all(
            math.isfinite(value)
            for value in (x, y, box_width, box_height, *(v for p in landmarks for v in p))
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

        x2, y2 = x + box_width, y + box_height
        margin_x, margin_y = 0.015 * width, 0.015 * height
        if x < margin_x or y < margin_y or x2 > width - margin_x or y2 > height - margin_y:
            return None

        tolerance_x, tolerance_y = 0.04 * box_width, 0.04 * box_height
        visible_landmarks = [
            (point_x, point_y)
            for point_x, point_y in landmarks
            if x - tolerance_x <= point_x <= x2 + tolerance_x
            and y - tolerance_y <= point_y <= y2 + tolerance_y
            and 0 <= point_x < width
            and 0 <= point_y < height
        ]
        if len(visible_landmarks) < self.min_visible_landmarks:
            return None

        eye_left = self._mean_point(landmarks[36:42])
        eye_right = self._mean_point(landmarks[42:48])
        nose = landmarks[30]
        mouth_left, mouth_right = landmarks[48], landmarks[54]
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

        crop_x1, crop_y1 = max(0, int(x)), max(0, int(y))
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
        score = (
            0.20 * size_score
            + 0.35 * sharpness_score
            + 0.35 * pose_score
            + 0.10 * min(1.0, max(0.0, confidence))
        )
        return FaceQuality(score, ((x + x2) / 2 / width, (y + y2) / 2 / height))

    @staticmethod
    def _mean_point(points: list[tuple[float, float]]) -> tuple[float, float]:
        return (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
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
