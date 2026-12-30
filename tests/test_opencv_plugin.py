import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from face_app.models import VideoFrame, VideoSource
from face_app.opencv_plugin import FaceQuality, OpenCVPlugin
from face_app.plugin_interface import PluginExecutionError


def face_row(
    *,
    x: float = 100,
    y: float = 70,
    width: float = 200,
    height: float = 240,
    eye_y: float = 145,
    nose_x: float = 200,
    nose_y: float = 180,
    confidence: float = 0.95,
) -> np.ndarray:
    return np.array(
        [
            x,
            y,
            width,
            height,
            x + 60,
            y + eye_y - 70,
            x + width - 60,
            y + eye_y - 70,
            nose_x,
            nose_y,
            x + 70,
            y + 220,
            x + width - 70,
            y + 220,
            confidence,
        ],
        dtype=np.float32,
    )


class TestOpenCVPlugin(unittest.TestCase):
    def test_selects_highest_scoring_frame_and_returns_its_timestamp(self) -> None:
        class FakeDetector:
            def __init__(self) -> None:
                self.input_sizes: list[tuple[int, int]] = []

            def setInputSize(self, size: tuple[int, int]) -> None:
                self.input_sizes.append(size)

            def detect(self, image: np.ndarray) -> tuple[None, np.ndarray]:
                return None, np.array([face_row()], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "yunet.onnx"
            model_path.write_bytes(b"x" * 2048)
            frames = [
                VideoFrame(i, i * 40, np.full((400, 400, 3), i, dtype=np.uint8))
                for i in range(3)
            ]
            detector = FakeDetector()
            plugin = OpenCVPlugin(
                model_path=model_path,
                detector_factory=lambda _: detector,
            )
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
        self.assertEqual(detector.input_sizes, [(400, 400)] * 3)

    def test_scores_frontal_sharp_face_and_rejects_turns_clips_and_blur(self) -> None:
        rng = np.random.default_rng(42)
        sharp_image = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)
        blurry_image = cv2.GaussianBlur(sharp_image, (31, 31), 0)
        plugin = OpenCVPlugin(model_path=Path("unused.onnx"))

        self.assertIsNotNone(plugin._score_face(face_row(), sharp_image, cv2))
        self.assertIsNone(plugin._score_face(face_row(nose_x=245), sharp_image, cv2))
        self.assertIsNone(plugin._score_face(face_row(x=0), sharp_image, cv2))
        self.assertIsNone(plugin._score_face(face_row(), blurry_image, cv2))

    def test_rejects_faces_that_are_too_small_or_too_large(self) -> None:
        image = np.random.default_rng(8).integers(0, 256, (400, 400, 3), dtype=np.uint8)
        plugin = OpenCVPlugin(model_path=Path("unused.onnx"))

        self.assertIsNone(
            plugin._score_face(face_row(width=50, height=60), image, cv2)
        )
        self.assertIsNone(
            plugin._score_face(face_row(width=360, height=360), image, cv2)
        )

    def test_rejects_empty_model_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "empty.onnx"
            for contents in (b"", b"version https://git-lfs.github.com/spec/v1\n"):
                with self.subTest(contents=contents):
                    model_path.write_bytes(contents)
                    with self.assertRaises(PluginExecutionError):
                        OpenCVPlugin(model_path=model_path)._get_model_path()


if __name__ == "__main__":
    unittest.main()
