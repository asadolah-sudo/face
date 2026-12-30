import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import cv2
import numpy as np

from face_app.models import VideoFrame, VideoSource
from face_app.plugin_interface import PluginExecutionError
from face_app.pyfeat_plugin import FaceQuality, PyFeatPlugin


def pyfeat_detection(
    *,
    box: tuple[float, float, float, float] = (100, 70, 200, 240),
    nose_x: float = 200,
    confidence: float = 0.95,
) -> dict[str, float]:
    x, y, width, height = box
    detection = {
        "FaceRectX": x,
        "FaceRectY": y,
        "FaceRectWidth": width,
        "FaceRectHeight": height,
        "FaceScore": confidence,
    }
    landmarks = [
        (x + 25 + (index % 8) * 20, y + 20 + (index % 10) * 20)
        for index in range(68)
    ]
    for index in range(36, 42):
        landmarks[index] = (x + 55 + (index - 36) * 4, y + 75)
    for index in range(42, 48):
        landmarks[index] = (x + 145 + (index - 42) * 4, y + 75)
    landmarks[30] = (nose_x, y + 125)
    landmarks[48] = (x + 60, y + 195)
    landmarks[54] = (x + 140, y + 195)
    for index, (point_x, point_y) in enumerate(landmarks):
        detection[f"x_{index}"] = point_x
        detection[f"y_{index}"] = point_y
    return detection


class TestPyFeatPlugin(unittest.TestCase):
    def test_selects_highest_scoring_frame_and_returns_timestamp(self) -> None:
        class FakeDetector:
            def detect(self, *_args: object, **_kwargs: object) -> list[dict[str, float]]:
                return [pyfeat_detection()]

        with tempfile.TemporaryDirectory() as temporary_directory:
            plugin = PyFeatPlugin(detector_factory=FakeDetector)
            frames = [
                VideoFrame(i, i * 40, np.full((400, 400, 3), i, dtype=np.uint8))
                for i in range(3)
            ]
            video = VideoSource(Path(temporary_directory) / "sample.mp4")
            torch_module = ModuleType("torch")
            torch_module.from_numpy = lambda _image: ModuleType("fake_tensor")
            fake_tensor = torch_module.from_numpy(None)
            fake_tensor.unsqueeze = lambda _axis: object()
            torch_module.from_numpy = lambda _image: fake_tensor
            with (
                patch.object(VideoSource, "frames", return_value=iter(frames)),
                patch.dict("sys.modules", {"torch": torch_module}),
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
        plugin = PyFeatPlugin(detector_factory=lambda: None)

        self.assertIsNotNone(plugin._score_face(pyfeat_detection(), sharp_image, 1, 1, cv2))
        self.assertIsNone(
            plugin._score_face(
                pyfeat_detection(nose_x=245),
                sharp_image,
                1,
                1,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(
                pyfeat_detection(box=(0, 70, 200, 240)),
                sharp_image,
                1,
                1,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(pyfeat_detection(), blurry_image, 1, 1, cv2)
        )
        self.assertIsNone(
            plugin._score_face(
                pyfeat_detection(confidence=0.1),
                sharp_image,
                1,
                1,
                cv2,
            )
        )

        partial_face = pyfeat_detection()
        for index in range(12):
            partial_face[f"x_{index}"] = float("nan")
        self.assertIsNone(
            plugin._score_face(partial_face, sharp_image, 1, 1, cv2)
        )

    def test_rejects_faces_that_are_too_small_or_too_large(self) -> None:
        image = np.random.default_rng(8).integers(0, 256, (400, 400, 3), dtype=np.uint8)
        plugin = PyFeatPlugin(detector_factory=lambda: None)

        self.assertIsNone(
            plugin._score_face(
                pyfeat_detection(box=(100, 100, 50, 60)),
                image,
                1,
                1,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(
                pyfeat_detection(box=(20, 20, 360, 360)),
                image,
                1,
                1,
                cv2,
            )
        )

    def test_initialization_disables_unused_pyfeat_heads(self) -> None:
        observed_arguments: list[dict[str, object]] = []

        def detector_factory(**kwargs: object) -> object:
            observed_arguments.append(kwargs)
            return object()

        plugin = PyFeatPlugin()
        feat_module = ModuleType("feat")
        detector_module = ModuleType("feat.detector")
        detector_module.Detectorv1 = detector_factory
        with patch.dict(
            "sys.modules",
            {"feat": feat_module, "feat.detector": detector_module},
        ):
            detector = plugin._create_detector()

        self.assertIsNotNone(detector)
        self.assertEqual(
            observed_arguments[0],
            {
                "face_model": "retinaface",
                "landmark_model": "mobilefacenet",
                "au_model": None,
                "emotion_model": None,
                "identity_model": None,
                "gaze_model": None,
                "device": "cpu",
            },
        )

    def test_surfaces_model_initialization_errors(self) -> None:
        plugin = PyFeatPlugin(
            detector_factory=lambda: (_ for _ in ()).throw(RuntimeError("model unavailable"))
        )
        with self.assertRaisesRegex(PluginExecutionError, "model unavailable"):
            plugin._create_detector()


if __name__ == "__main__":
    unittest.main()
