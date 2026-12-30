import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from face_app.mediapipe_plugin import (
    POSE_LANDMARKS,
    POSE_MODEL_POINTS,
    FaceQuality,
    MediaPipePlugin,
)
from face_app.models import VideoFrame, VideoSource
from face_app.plugin_interface import PluginExecutionError


class TestMediaPipePlugin(unittest.TestCase):
    def test_selects_highest_scoring_frame_and_keeps_timestamps_monotonic(self) -> None:
        class FakeLandmarker:
            def __init__(self) -> None:
                self.timestamps: list[int] = []
                self.closed = False

            def detect_for_video(self, _image: object, timestamp: int) -> object:
                self.timestamps.append(timestamp)
                return SimpleNamespace(face_landmarks=[[object()]])

            def close(self) -> None:
                self.closed = True

        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "model.task"
            with zipfile.ZipFile(model_path, "w") as model:
                model.writestr("model.txt", "test")

            frames = [
                VideoFrame(0, 0, np.full((32, 32, 3), 1, dtype=np.uint8)),
                VideoFrame(1, 0, np.full((32, 32, 3), 2, dtype=np.uint8)),
                VideoFrame(2, 33, np.full((32, 32, 3), 3, dtype=np.uint8)),
            ]
            landmarker = FakeLandmarker()
            plugin = MediaPipePlugin(
                model_path=model_path,
                landmarker_factory=lambda _: landmarker,
                image_factory=lambda rgb: rgb,
            )
            video = VideoSource(Path("sample.mp4"))
            with (
                patch.object(VideoSource, "frames", return_value=iter(frames)),
                patch.object(
                    plugin,
                    "_score_face",
                    side_effect=lambda _, image, __: FaceQuality(
                        score=float(image[0, 0, 0]),
                        center=(0.5, 0.5),
                    ),
                ),
            ):
                result = plugin.detect(video)

        self.assertEqual(result.frame_number, 2)
        self.assertEqual(result.timestamp_ms, 33)
        self.assertEqual(int(result.image[0, 0, 0]), 3)
        self.assertEqual(landmarker.timestamps, [0, 1, 33])
        self.assertTrue(landmarker.closed)
        self.assertIsNot(result.image, frames[2].image)

    def test_rejects_face_mesh_clipped_by_frame_boundary(self) -> None:
        image = np.random.default_rng(4).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        landmarks = [
            SimpleNamespace(
                x=0.30 + (index % 20) * 0.018,
                y=0.24 + (index % 25) * 0.019,
                presence=None,
            )
            for index in range(468)
        ]
        plugin = MediaPipePlugin(model_path=Path("unused.task"))
        with patch.object(plugin, "_head_pose", return_value=(0.0, 0.0, 0.0)):
            self.assertIsNotNone(plugin._score_face(landmarks, image, cv2))
            landmarks[0] = SimpleNamespace(x=1.01, y=0.5, presence=None)
            self.assertIsNone(plugin._score_face(landmarks, image, cv2))
            landmarks[0] = SimpleNamespace(x=0.5, y=0.5, presence=None)
            landmarks[33] = SimpleNamespace(
                x=landmarks[33].x,
                y=landmarks[33].y,
                presence=0.1,
            )
            self.assertIsNone(plugin._score_face(landmarks, image, cv2))

    def test_head_pose_estimate_is_frontal_for_frontal_landmarks(self) -> None:
        width, height = 640, 480
        focal_length = float(max(width, height))
        camera_matrix = np.array(
            [
                [focal_length, 0, width / 2],
                [0, focal_length, height / 2],
                [0, 0, 1],
            ],
            dtype="double",
        )
        projected, _ = cv2.projectPoints(
            np.asarray(POSE_MODEL_POINTS, dtype="double"),
            np.zeros((3, 1)),
            np.array([[0.0], [0.0], [1000.0]]),
            camera_matrix,
            np.zeros((4, 1)),
        )
        points = [(0.5, 0.5)] * 468
        for index, (x, y) in zip(POSE_LANDMARKS, projected.reshape(-1, 2), strict=True):
            points[index] = (x / width, y / height)

        yaw, pitch, roll = MediaPipePlugin._head_pose(points, width, height, cv2)

        self.assertAlmostEqual(yaw, 0.0, delta=0.1)
        self.assertAlmostEqual(pitch, 0.0, delta=0.1)
        self.assertAlmostEqual(roll, 0.0, delta=0.1)

    def test_reports_invalid_cached_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "invalid.task"
            model_path.write_text("not a model")

            with self.assertRaises(PluginExecutionError):
                MediaPipePlugin(model_path=model_path)._get_model_path()


if __name__ == "__main__":
    unittest.main()
