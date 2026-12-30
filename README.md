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

The six plugins are currently registered placeholders and do not perform face
detection yet; each reports that it is unimplemented. OpenCV is used only for
shared sequential video decoding and JPEG writing. The `opencv` detector itself
is a separate plugin and remains unimplemented.

## Adding a plugin

Implement `FaceDetectionPlugin.detect(video)` and return a `DetectionResult`
containing the selected frame number, timestamp in milliseconds, and image.
Iterate over `video.frames()` rather than collecting decoded frames, so memory
use remains bounded. Register the plugin type in `face_app.plugins.PLUGIN_TYPES`;
the corresponding CLI flag will be generated automatically.
