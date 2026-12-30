import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from face_app.insightface_plugin import FaceQuality, InsightFacePlugin
from face_app.models import VideoFrame, VideoSource
from face_app.plugin_interface import PluginExecutionError


def insight_face(
    *,
    box: tuple[float, float, float, float] = (100, 70, 300, 310),
    nose_x: float = 200,
    confidence: float = 0.95,
) -> SimpleNamespace:
    x1, y1, x2, y2 = box
    return SimpleNamespace(
        bbox=np.array(box, dtype=np.float32),
        kps=np.array(
            [
                (x1 + 60, y1 + 75),
                (x2 - 60, y1 + 75),
                (nose_x, y1 + 110),
                (x1 + 70, y1 + 190),
                (x2 - 70, y1 + 190),
            ],
            dtype=np.float32,
        ),
        det_score=confidence,
    )


class TestInsightFacePlugin(unittest.TestCase):
    def test_selects_highest_scoring_frame_and_returns_its_timestamp(self) -> None:
        class FakeApp:
            def __init__(self) -> None:
                self.prepare_options: tuple[int, tuple[int, int]] | None = None

            def prepare(self, *, ctx_id: int, det_size: tuple[int, int]) -> None:
                self.prepare_options = (ctx_id, det_size)

            def get(self, _image: np.ndarray) -> list[SimpleNamespace]:
                return [insight_face()]

        with tempfile.TemporaryDirectory() as temporary_directory:
            app = FakeApp()
            app_options: dict[str, object] = {}

            def create_app(**kwargs: object) -> FakeApp:
                app_options.update(kwargs)
                return app

            plugin = InsightFacePlugin(
                model_root=Path(temporary_directory),
                app_factory=create_app,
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
        self.assertEqual(app.prepare_options, (-1, (640, 640)))
        self.assertEqual(app_options["name"], "buffalo_sc")
        self.assertEqual(app_options["allowed_modules"], ["detection"])
        self.assertEqual(app_options["providers"], ["CPUExecutionProvider"])

    def test_scores_frontal_sharp_face_and_rejects_pose_clip_blur_and_low_confidence(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        sharp_image = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)
        blurry_image = cv2.GaussianBlur(sharp_image, (31, 31), 0)
        plugin = InsightFacePlugin(model_root=Path("unused"))

        self.assertIsNotNone(plugin._score_face(insight_face(), sharp_image, 1.0, cv2))
        self.assertIsNone(
            plugin._score_face(insight_face(nose_x=245), sharp_image, 1.0, cv2)
        )
        self.assertIsNone(
            plugin._score_face(
                insight_face(box=(0, 70, 200, 310)),
                sharp_image,
                1.0,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(insight_face(), blurry_image, 1.0, cv2)
        )
        self.assertIsNone(
            plugin._score_face(
                insight_face(confidence=0.2),
                sharp_image,
                1.0,
                cv2,
            )
        )

    def test_rejects_faces_that_are_too_small_or_too_large(self) -> None:
        image = np.random.default_rng(8).integers(0, 256, (400, 400, 3), dtype=np.uint8)
        plugin = InsightFacePlugin(model_root=Path("unused"))

        self.assertIsNone(
            plugin._score_face(
                insight_face(box=(100, 70, 150, 130)),
                image,
                1.0,
                cv2,
            )
        )
        self.assertIsNone(
            plugin._score_face(
                insight_face(box=(20, 20, 380, 380)),
                image,
                1.0,
                cv2,
            )
        )

    def test_surfaces_model_initialization_errors(self) -> None:
        plugin = InsightFacePlugin(
            model_root=Path("missing-models"),
            app_factory=lambda **_: (_ for _ in ()).throw(RuntimeError("model unavailable")),
        )
        with self.assertRaisesRegex(PluginExecutionError, "model unavailable"):
            plugin._create_app()


if __name__ == "__main__":
    unittest.main()
