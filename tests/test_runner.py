import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from face_app.models import DetectionResult, VideoSource
from face_app.plugins import FaceDetectionPlugin, create_plugins
from face_app.runner import discover_videos, output_path, process_videos, timestamp_label


class TestRunner(unittest.TestCase):
    def test_create_plugins_defaults_to_all_registered_in_order(self) -> None:
        self.assertEqual(
            [plugin.name for plugin in create_plugins()],
            ["mediapipe", "opencv", "insightface", "uniface", "deepface", "pyfeat"],
        )

    def test_folder_discovery_is_recursive_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            nested = root / "nested"
            nested.mkdir()
            first = root / "first.mp4"
            second = nested / "second.AVI"
            ignored = nested / "notes.txt"
            first.touch()
            second.touch()
            ignored.touch()

            videos = discover_videos([root, first])

            self.assertEqual(videos, [first, second])

    def test_timestamp_and_output_name(self) -> None:
        video = Path("/videos/interview.mp4")
        result = DetectionResult(frame_number=12, timestamp_ms=3_661_999, image=None)

        self.assertEqual(timestamp_label(result.timestamp_ms), "01:01:01")
        self.assertEqual(
            output_path(video, "mediapipe", result),
            Path("/videos/interview_mediapipe_01:01:01.jpg"),
        )

    def test_plugins_run_sequentially_and_save_each_result(self) -> None:
        calls: list[tuple[str, Path]] = []

        class FakePlugin(FaceDetectionPlugin):
            def __init__(self, name: str) -> None:
                self.name = name

            def detect(self, video: VideoSource) -> DetectionResult:
                calls.append((self.name, video.path))
                return DetectionResult(0, 0, image=self.name)

        with tempfile.TemporaryDirectory() as temporary_directory:
            video = Path(temporary_directory) / "clip.mp4"
            video.touch()
            written: list[Path] = []
            with patch(
                "face_app.runner.write_frame",
                side_effect=lambda path, _: written.append(path),
            ):
                status = process_videos(
                    [video],
                    [FakePlugin("first"), FakePlugin("second")],
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                )

        self.assertEqual(status, 0)
        self.assertEqual([name for name, _ in calls], ["first", "second"])
        self.assertEqual(len(written), 2)


if __name__ == "__main__":
    unittest.main()
