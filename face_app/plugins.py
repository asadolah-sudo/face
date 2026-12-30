from .models import DetectionResult, VideoSource
from .plugin_interface import (
    FaceDetectionPlugin,
    PluginNotImplementedError,
)


class UnimplementedPlugin(FaceDetectionPlugin):
    def detect(self, video: VideoSource) -> DetectionResult:
        raise PluginNotImplementedError(
            f"The {self.name} plugin is registered but has not been implemented."
        )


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


def _plugin_types() -> tuple[type[FaceDetectionPlugin], ...]:
    from .mediapipe_plugin import MediaPipePlugin

    return (
        MediaPipePlugin,
        OpenCVPlugin,
        InsightFacePlugin,
        UniFacePlugin,
        DeepFacePlugin,
        PyFeatPlugin,
    )


PLUGIN_TYPES = _plugin_types()


def create_plugins(names: list[str] | None = None) -> list[FaceDetectionPlugin]:
    """Create plugin instances in the requested order, or registry order if omitted."""
    by_name = {plugin_type.name: plugin_type for plugin_type in PLUGIN_TYPES}
    selected = names if names is not None else list(by_name)
    return [by_name[name]() for name in selected]
