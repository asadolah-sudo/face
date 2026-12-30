from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import DetectionResult, VideoSource
from .plugin_interface import FaceDetectionPlugin, PluginExecutionError

MODEL_PACK = "buffalo_sc"
MAX_INFERENCE_DIMENSION = 1280


@dataclass(frozen=True)
class FaceQuality:
    score: float
    center: tuple[float, float]


class InsightFacePlugin(FaceDetectionPlugin):
    """Select a sharp, near-frontal SCRFD face at a usable size."""

    name = "insightface"
    target_face_area = 0.18
    min_face_area = 0.025
    max_face_area = 0.45
    min_detection_confidence = 0.65
    min_sharpness = 25.0
    max_roll_degrees = 25.0
    max_eye_asymmetry = 0.22
    max_nose_offset = 0.20
    max_mouth_asymmetry = 0.30

    def __init__(
        self,
        *,
        model_root: Path | None = None,
        app_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_root = model_root or Path(
            os.environ.get(
                "FACE_INSIGHTFACE_MODEL_ROOT",
                Path.home() / ".cache" / "face" / "insightface",
            )
        ).expanduser()
        self.app_factory = app_factory

    def detect(self, video: VideoSource) -> DetectionResult:
        import cv2

        app = self._create_app()
        best: DetectionResult | None = None
        best_score = -1.0
        previous_centers: list[tuple[float, float]] = []

        try:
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

                faces = app.get(inference_image)
                candidates: list[tuple[float, FaceQuality]] = []
                for face in faces:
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
        except (OSError, RuntimeError, ValueError) as error:
            raise PluginExecutionError(
                f"{video.path}: InsightFace SCRFD inference failed: {error}"
            ) from error

        if best is None:
            raise PluginExecutionError(
                f"{video.path}: InsightFace SCRFD found no face that met the thumbnail "
                "quality criteria."
            )
        return best

    def _create_app(self) -> Any:
        try:
            if self.app_factory is not None:
                app = self.app_factory(
                    name=MODEL_PACK,
                    allowed_modules=["detection"],
                    providers=["CPUExecutionProvider"],
                    root=str(self.model_root),
                )
            else:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(
                    name=MODEL_PACK,
                    allowed_modules=["detection"],
                    providers=["CPUExecutionProvider"],
                    root=str(self.model_root),
                )
            app.prepare(ctx_id=-1, det_size=(640, 640))
            return app
        except ImportError as error:
            raise PluginExecutionError(
                "The insightface plugin requires InsightFace and ONNX Runtime. "
                "Install project dependencies with `uv sync`."
            ) from error
        except (OSError, RuntimeError, ValueError) as error:
            raise PluginExecutionError(
                f"Could not initialize InsightFace model pack {MODEL_PACK}: {error}. "
                f"Model files are cached under {self.model_root}."
            ) from error

    def _score_face(
        self,
        face: Any,
        image: Any,
        scale: float,
        cv2: Any,
    ) -> FaceQuality | None:
        height, width = image.shape[:2]
        try:
            box = face.bbox.astype("float64", copy=True) / scale
            landmarks = face.kps.astype("float64", copy=True) / scale
            confidence = float(face.det_score)
        except (AttributeError, TypeError, ValueError):
            return None

        if (
            box.shape[0] < 4
            or landmarks.shape[0] < 5
            or not math.isfinite(confidence)
            or not all(math.isfinite(float(value)) for value in box[:4])
            or not all(math.isfinite(float(value)) for value in landmarks[:5].flat)
            or confidence < self.min_detection_confidence
        ):
            return None

        x1, y1, x2, y2 = (float(value) for value in box[:4])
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

        if (
            landmarks[:, 0].min() < x1
            or landmarks[:, 0].max() > x2
            or landmarks[:, 1].min() < y1
            or landmarks[:, 1].max() > y2
        ):
            return None
        eye_left, eye_right = sorted(landmarks[:2], key=lambda point: point[0])
        nose = landmarks[2]
        mouth_left, mouth_right = sorted(landmarks[3:5], key=lambda point: point[0])
        eye_vector = eye_right - eye_left
        eye_distance = float(math.dist(eye_left, eye_right))
        if eye_distance < 1:
            return None
        roll = abs(math.degrees(math.atan2(eye_vector[1], eye_vector[0])))
        if roll > self.max_roll_degrees:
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
            eye_asymmetry > self.max_eye_asymmetry
            or nose_offset > self.max_nose_offset
            or mouth_asymmetry > self.max_mouth_asymmetry
            or not 0.2 <= eye_to_nose_ratio <= 0.9
        ):
            return None

        crop_x1 = max(0, int(x1))
        crop_y1 = max(0, int(y1))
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
                + (roll / 15.0) ** 2
            )
        )
        confidence_score = min(1.0, confidence)
        score = (
            0.20 * size_score
            + 0.35 * sharpness_score
            + 0.35 * pose_score
            + 0.10 * confidence_score
        )
        return FaceQuality(
            score=score,
            center=((x1 + x2) / 2 / width, (y1 + y2) / 2 / height),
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
