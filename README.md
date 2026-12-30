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

The `opencv` plugin uses OpenCV's YuNet `FaceDetectorYN` and its five facial
landmarks to score face size, frontal alignment, and crop sharpness, with a
small penalty for face movement between adjacent frames. Its model is cached
under `~/.cache/face/models`; set `FACE_OPENCV_MODEL=/path/to/model.onnx` to
provide a local model. The OpenCV detector is distinct from shared video I/O.

The `insightface` plugin uses the SCRFD detector and five facial landmarks
from the lighter `buffalo_sc` model pack. It loads only the detection module, then
scores face size, frontal alignment, sharpness, and movement like the YuNet
plugin. The model pack is downloaded by InsightFace and cached under
`~/.cache/face/insightface`; set `FACE_INSIGHTFACE_MODEL_ROOT` to change the
cache location. InsightFace's pretrained model weights are licensed for
non-commercial research use only, which matches this project's intended use.
Do not use or redistribute the weights outside their
[license terms](https://github.com/deepinsight/insightface/tree/master/model_zoo).

The `uniface` plugin combines the SCRFD 500M detector with the eDifFIQA-T face
quality estimator. It ranks detected faces by learned quality, size,
five-point frontal alignment, sharpness, and movement. Model files are cached
under `~/.cache/face/uniface`; set `FACE_UNIFACE_MODEL_ROOT` to change the cache
location. SCRFD weights are restricted to non-commercial research use, which
matches this project's intended use; eDifFIQA weights are MIT-licensed. Review
UniFace's [model license attribution](https://github.com/yakhyo/uniface/blob/main/docs/license-attribution.md)
before use.

The `deepface` plugin uses DeepFace's RetinaFace detector through its ONNX
Runtime backend, then ranks faces by size, five-point frontal alignment,
sharpness, detector confidence, and movement. DeepFace has no dedicated
thumbnail-quality model, so quality is determined from those metrics. Model
weights are cached under `~/.deepface/weights`; set `FACE_DEEPFACE_HOME` to
change the DeepFace home directory. DeepFace's code is MIT-licensed, but
pretrained model weights have separate terms. This project uses the detector
weights for non-commercial research; review the
[DeepFace model and backend terms](https://github.com/serengil/deepface) before
use.

The `pyfeat` plugin uses Py-Feat's RetinaFace detector and MobileFaceNet
landmarks, with its AU, emotion, identity, and gaze heads disabled. It ranks
faces by size, landmark-based frontal alignment, crop sharpness, detector
confidence, and movement. Landmark geometry estimates head orientation, not
eye gaze. Py-Feat downloads its model files into its package resources
directory. The software is MIT-licensed, but pretrained weights and their
training data have separate restrictions and unresolved redistribution terms;
this plugin is intended only for non-commercial research. Review Py-Feat's
[dataset provenance and permission register](https://github.com/cosanlab/py-feat/blob/main/LICENSES/DATASETS.md)
before use.

## Adding a plugin

Implement `FaceDetectionPlugin.detect(video)` and return a `DetectionResult`
containing the selected frame number, timestamp in milliseconds, and image.
Iterate over `video.frames()` rather than collecting decoded frames, so memory
use remains bounded. Register the plugin type in `face_app.plugins.PLUGIN_TYPES`;
the corresponding CLI flag will be generated automatically.
