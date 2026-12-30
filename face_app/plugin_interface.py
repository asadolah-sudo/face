from abc import ABC, abstractmethod

from .models import DetectionResult, VideoSource


class PluginExecutionError(Exception):
    """Raised when a plugin cannot perform its detection."""


class PluginNotImplementedError(PluginExecutionError):
    """Raised by a registered plugin until its detector is implemented."""


class FaceDetectionPlugin(ABC):
    name: str

    @abstractmethod
    def detect(self, video: VideoSource) -> DetectionResult:
        """Return the chosen frame and its position in the video."""
