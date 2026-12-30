from collections.abc import Iterator
from pathlib import Path

from .models import VideoFrame


class VideoReadError(Exception):
    """Raised when a video cannot be decoded."""


def iter_video_frames(path: Path) -> Iterator[VideoFrame]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoReadError(f"Could not open video: {path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_number = 0
    try:
        while True:
            success, image = capture.read()
            if not success:
                break

            timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if timestamp_ms < 0 or (timestamp_ms == 0 and frame_number > 0):
                timestamp_ms = frame_number * 1000 / fps if fps > 0 else 0

            yield VideoFrame(
                number=frame_number,
                timestamp_ms=round(timestamp_ms),
                image=image,
            )
            frame_number += 1
    finally:
        capture.release()


def write_frame(path: Path, image: object) -> None:
    import cv2

    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")
