# face

Finds a candidate video frame for a thumbnail through independent face-detection
plugins. Each plugin receives a streaming `VideoSource` and returns one
`DetectionResult`; plugins run sequentially, and decoded frames are not retained
as a collection.

## Usage

```sh
uv run python face.py --mediapipe --opencv file.mp4
uv run python face.py --mediapipe --pyfeat file1.mp4 file2.avi
uv run python face.py --mediapipe --opencv folder
uv run python face.py file.mp4
```

Video paths may be mixed with folders, which are scanned recursively. Without
plugin flags, every registered plugin is selected. Successful results are saved
next to their source video as `<video>_<plugin>_HH:MM:SS.jpg`.

The `mediapipe` plugin uses MediaPipe Tasks Face Landmarker, which combines face
detection and a 3D facial landmark mesh. It scans frames sequentially, then
scores face size, sharpness, head pose, and landmark coverage; faces that are
clipped, too small/large, blurry, or substantially turned away are rejected.
The highest-scoring frame is retained and returned. The first run downloads the
Face Landmarker model into `~/.cache/face/models`; no model is stored in the
repository. To use a pre-downloaded model or avoid the default model download,
set `FACE_MEDIAPIPE_MODEL=/path/to/face_landmarker.task`. OpenCV is used for
shared video decoding, image analysis, and JPEG writing.

The other five plugins (`opencv`, `insightface`, `uniface`, `deepface`, and
`pyfeat`) remain registered placeholders and report that they are unimplemented.
The `opencv` detector is separate from OpenCV's shared video I/O.

## Adding a plugin

Implement `FaceDetectionPlugin.detect(video)` and return a `DetectionResult`
containing the selected frame number, timestamp in milliseconds, and image.
Iterate over `video.frames()` rather than collecting decoded frames, so memory
use remains bounded. Register the plugin type in `face_app.plugins.PLUGIN_TYPES`;
the corresponding CLI flag will be generated automatically.
