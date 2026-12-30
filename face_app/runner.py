from pathlib import Path
from typing import TextIO

from .models import DetectionResult, VideoSource
from .plugin_interface import PluginExecutionError
from .plugins import FaceDetectionPlugin
from .video import VideoReadError, write_frame

VIDEO_EXTENSIONS = frozenset(
    {
        ".3gp",
        ".avi",
        ".flv",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp4",
        ".mpeg",
        ".mpg",
        ".webm",
        ".wmv",
    }
)


def discover_videos(inputs: list[Path]) -> list[Path]:
    videos: dict[Path, Path] = {}
    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(f"Input does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                raise ValueError(f"Unsupported video file extension: {path}")
            videos[path.resolve()] = path
        elif path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if candidate.is_file() and candidate.suffix.lower() in VIDEO_EXTENSIONS:
                    videos[candidate.resolve()] = candidate
        else:
            raise ValueError(f"Input is neither a file nor a directory: {path}")
    return sorted(videos.values(), key=lambda item: str(item).casefold())


def timestamp_label(timestamp_ms: int) -> str:
    total_seconds = max(0, timestamp_ms) // 1000
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def output_path(video: Path, plugin_name: str, result: DetectionResult) -> Path:
    timestamp = timestamp_label(result.timestamp_ms)
    return video.with_name(f"{video.stem}_{plugin_name}_{timestamp}.jpg")


def process_videos(
    videos: list[Path],
    plugins: list[FaceDetectionPlugin],
    *,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    failures = 0
    for video_path in videos:
        for plugin in plugins:
            try:
                result = plugin.detect(VideoSource(video_path))
                destination = output_path(video_path, plugin.name, result)
                write_frame(destination, result.image)
                print(
                    f"{video_path}: {plugin.name} selected frame {result.frame_number} "
                    f"at {timestamp_label(result.timestamp_ms)} -> {destination}",
                    file=stdout,
                )
            except PluginExecutionError as error:
                failures += 1
                print(f"{video_path}: {error}", file=stderr)
            except VideoReadError as error:
                failures += 1
                print(f"{video_path}: {plugin.name}: {error}", file=stderr)
            except OSError as error:
                failures += 1
                print(f"{video_path}: {plugin.name}: {error}", file=stderr)
    return 1 if failures else 0
