from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VideoFrame:
    number: int
    timestamp_ms: int
    image: Any


@dataclass(frozen=True)
class DetectionResult:
    frame_number: int
    timestamp_ms: int
    image: Any


@dataclass(frozen=True)
class VideoSource:
    path: Path

    def frames(self) -> Iterator[VideoFrame]:
        """Yield frames sequentially; memory use stays bounded to the current frame."""
        from .video import iter_video_frames

        return iter_video_frames(self.path)
