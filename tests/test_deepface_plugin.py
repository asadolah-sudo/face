import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from face_app.deepface_plugin import DeepFacePlugin, FaceQuality
from face_app.models import VideoFrame, VideoSource
from face_app.plugin_interface import PluginExecutionError


def deepface_detection(
    *,
    box: tuple[float, float, float, float] = (100, 70, 200, 240),
    nose_x: float = 200,
    confidence: float = 0.95,
) -> SimpleNamespace:
    x, y, width, height = box
    return SimpleNamespace(
        facial_area=SimpleNamespace(
            x=x,
            y=y,
            w=width,
            h=height,
            left_eye=(x + 60, y + 75),
            right_eye=(x + width - 60, y + 75),
            nose=(nose_x, y + 110),
            mouth_left=(x + 70, y + 190),
            mouth_right=(x + width - 70, y + 190),
        ),
        confidence=confidence,
    )


class TestDeepFacePlugin(unittest.TestCase):
    def test_selects_highest_scoring_frame_and_returns_timestamp(self) -> None:
        class FakeDetector:
            def detect_faces(self, _image: np.ndarray) -> list[SimpleNamespace]:
                return [deepface_detection()]

        with tempfile.TemporaryDirectory() as temporary_directory:
            plugin = DeepFacePlugin(
                deepface_home=Path(temporary_directory),
                detector_factory=FakeDetector,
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

    def test_scores_frontal_sharp_face_and_rejects_pose_clip_blur_and_confidence(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        sharp_image = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)
        blurry_image = cv2.GaussianBlur(sharp_image, (31, 31), 0)
        plugin = DeepFacePlugin(deepface_home=Path("unused"))

        self.assertIsNotNone(plugin._score_face(deepface_detection(), sharp_image, 1.0, cv2))
        self.assertIsNone(
            plugin._score_face(
                deepface_detection(nose_x=245),
                sharp_image,
                1.0,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(
                deepface_detection(box=(0, 70, 200, 240)),
                sharp_image,
                1.0,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(deepface_detection(), blurry_image, 1.0, cv2)
        )
        self.assertIsNone(
            plugin._score_face(
                deepface_detection(confidence=0.1),
                sharp_image,
                1.0,
                cv2,
            )
        )
        partial_face = deepface_detection()
        partial_face.facial_area.nose = None
        self.assertIsNone(plugin._score_face(partial_face, sharp_image, 1.0, cv2))

    def test_rejects_faces_that_are_too_small_or_too_large(self) -> None:
        image = np.random.default_rng(8).integers(0, 256, (400, 400, 3), dtype=np.uint8)
        plugin = DeepFacePlugin(deepface_home=Path("unused"))

        self.assertIsNone(
            plugin._score_face(
                deepface_detection(box=(100, 70, 50, 60)),
                image,
                1.0,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(
                deepface_detection(box=(20, 20, 360, 360)),
                image,
                1.0,
                cv2,
            )
        )

    def test_initialization_restores_deepface_home_environment(self) -> None:
        class FakeModule:
            def detect_faces(self, _image: np.ndarray) -> list[SimpleNamespace]:
                return []

        with tempfile.TemporaryDirectory() as temporary_directory:
            observed_home: list[str] = []

            def create_detector() -> FakeModule:
                observed_home.append(os.environ["DEEPFACE_HOME"])
                return FakeModule()

            plugin = DeepFacePlugin(
                deepface_home=Path(temporary_directory),
                detector_factory=create_detector,
            )
            with patch.dict(os.environ, {"DEEPFACE_HOME": "prior-home"}):
                plugin._create_detector()
                self.assertEqual(os.environ["DEEPFACE_HOME"], "prior-home")

        self.assertEqual(observed_home, [temporary_directory])

    def test_surfaces_model_initialization_errors(self) -> None:
        plugin = DeepFacePlugin(
            deepface_home=Path("missing-models"),
            detector_factory=lambda: (_ for _ in ()).throw(RuntimeError("model unavailable")),
        )
        with self.assertRaisesRegex(PluginExecutionError, "model unavailable"):
            plugin._create_detector()


if __name__ == "__main__":
    unittest.main()
