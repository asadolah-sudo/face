from abc import ABC, abstractmethod

from .models import DetectionResult, VideoSource


class PluginNotImplementedError(Exception):
    """Raised by a registered plugin until its detector is implemented."""


class FaceDetectionPlugin(ABC):
    name: str

    @abstractmethod
    def detect(self, video: VideoSource) -> DetectionResult:
        """Return the chosen frame and its position in the video."""


class UnimplementedPlugin(FaceDetectionPlugin):
    def detect(self, video: VideoSource) -> DetectionResult:
        raise PluginNotImplementedError(
            f"The {self.name} plugin is registered but has not been implemented."
        )


class MediaPipePlugin(UnimplementedPlugin):
    name = "mediapipe"


class OpenCVPlugin(UnimplementedPlugin):
    name = "opencv"


class InsightFacePlugin(UnimplementedPlugin):
    name = "insightface"


class UniFacePlugin(UnimplementedPlugin):
    name = "uniface"


class DeepFacePlugin(UnimplementedPlugin):
    name = "deepface"


class PyFeatPlugin(UnimplementedPlugin):
    name = "pyfeat"


PLUGIN_TYPES: tuple[type[FaceDetectionPlugin], ...] = (
    MediaPipePlugin,
    OpenCVPlugin,
    InsightFacePlugin,
    UniFacePlugin,
    DeepFacePlugin,
    PyFeatPlugin,
)


def create_plugins(names: list[str] | None = None) -> list[FaceDetectionPlugin]:
    """Create plugin instances in the requested order, or registry order if omitted."""
    by_name = {plugin_type.name: plugin_type for plugin_type in PLUGIN_TYPES}
    selected = names if names is not None else list(by_name)
    return [by_name[name]() for name in selected]
