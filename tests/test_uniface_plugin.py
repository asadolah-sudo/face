import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from face_app.models import VideoFrame, VideoSource
from face_app.plugin_interface import PluginExecutionError
from face_app.uniface_plugin import FaceQuality, UniFacePlugin


def uniface_face(
    *,
    box: tuple[float, float, float, float] = (100, 70, 300, 310),
    nose_x: float = 200,
    confidence: float = 0.95,
) -> SimpleNamespace:
    x1, y1, x2, y2 = box
    return SimpleNamespace(
        bbox=np.array(box, dtype=np.float32),
        landmarks=np.array(
            [
                (x1 + 60, y1 + 75),
                (x2 - 60, y1 + 75),
                (nose_x, y1 + 110),
                (x1 + 70, y1 + 190),
                (x2 - 70, y1 + 190),
            ],
            dtype=np.float32,
        ),
        confidence=confidence,
    )


class TestUniFacePlugin(unittest.TestCase):
    def test_selects_highest_scoring_frame_and_returns_timestamp(self) -> None:
        class FakeDetector:
            def detect(self, _image: np.ndarray) -> list[SimpleNamespace]:
                return [uniface_face()]

        class FakeQualityEstimator:
            def predict(self, _image: np.ndarray, _landmarks: np.ndarray) -> object:
                return SimpleNamespace(score=0.8)

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_root = Path(temporary_directory)
            plugin = UniFacePlugin(
                model_root=model_root,
                detector_factory=FakeDetector,
                quality_factory=FakeQualityEstimator,
            )
            frames = [
                VideoFrame(i, i * 40, np.full((400, 400, 3), i, dtype=np.uint8))
                for i in range(3)
            ]
            video = VideoSource(Path("sample.mp4"))
            with (
                patch.object(VideoSource, "frames", return_value=iter(frames)),
                patch.object(
                    plugin,
                    "_score_face",
                    side_effect=[
                        FaceQuality(0.3, (0.5, 0.5)),
                        FaceQuality(0.7, (0.5, 0.5)),
                        FaceQuality(0.5, (0.5, 0.5)),
                    ],
                ),
            ):
                result = plugin.detect(video)

        self.assertEqual(result.frame_number, 1)
        self.assertEqual(result.timestamp_ms, 40)
        self.assertIsNot(result.image, frames[1].image)

    def test_scores_good_face_and_rejects_pose_clip_blur_and_low_quality(self) -> None:
        rng = np.random.default_rng(42)
        sharp_image = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)
        blurry_image = cv2.GaussianBlur(sharp_image, (31, 31), 0)
        plugin = UniFacePlugin(model_root=Path("unused"))
        quality = SimpleNamespace(predict=lambda *_: SimpleNamespace(score=0.8))

        self.assertIsNotNone(plugin._score_face(uniface_face(), sharp_image, quality, cv2))
        self.assertIsNone(
            plugin._score_face(uniface_face(nose_x=245), sharp_image, quality, cv2)
        )
        self.assertIsNone(
            plugin._score_face(
                uniface_face(box=(0, 70, 200, 310)),
                sharp_image,
                quality,
                cv2,
            )
        )
        self.assertIsNone(plugin._score_face(uniface_face(), blurry_image, quality, cv2))
        low_quality = SimpleNamespace(predict=lambda *_: SimpleNamespace(score=0.1))
        self.assertIsNone(
            plugin._score_face(uniface_face(), sharp_image, low_quality, cv2)
        )

    def test_rejects_faces_that_are_too_small_or_too_large(self) -> None:
        image = np.random.default_rng(8).integers(0, 256, (400, 400, 3), dtype=np.uint8)
        plugin = UniFacePlugin(model_root=Path("unused"))
        quality = SimpleNamespace(predict=lambda *_: SimpleNamespace(score=0.8))

        self.assertIsNone(
            plugin._score_face(
                uniface_face(box=(100, 70, 150, 130)),
                image,
                quality,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(
                uniface_face(box=(20, 20, 380, 380)),
                image,
                quality,
                cv2,
            )
        )

    def test_initialization_restores_model_cache_environment(self) -> None:
        class FakeDetector:
            def __init__(self) -> None:
                self.cache_dir: str | None = None

        with tempfile.TemporaryDirectory() as temporary_directory:
            detector = FakeDetector()

            def detector_factory() -> FakeDetector:
                detector.cache_dir = os.environ.get("UNIFACE_CACHE_DIR")
                return detector

            plugin = UniFacePlugin(
                model_root=Path(temporary_directory),
                detector_factory=detector_factory,
                quality_factory=lambda: object(),
            )
            with patch.dict(os.environ, {"UNIFACE_CACHE_DIR": "previous-cache"}):
                plugin._create_models()
                self.assertEqual(os.environ["UNIFACE_CACHE_DIR"], "previous-cache")

        self.assertEqual(detector.cache_dir, temporary_directory)

    def test_surfaces_model_initialization_errors(self) -> None:
        plugin = UniFacePlugin(
            model_root=Path("missing-models"),
            detector_factory=lambda: (_ for _ in ()).throw(RuntimeError("model unavailable")),
            quality_factory=lambda: object(),
        )
        with self.assertRaisesRegex(PluginExecutionError, "model unavailable"):
            plugin._create_models()


if __name__ == "__main__":
    unittest.main()
