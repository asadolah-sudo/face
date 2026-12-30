# How to install and use face

This project scans videos and saves one candidate thumbnail image per selected
face-detection plugin. Each plugin analyzes the video independently. Video
frames are decoded and processed sequentially, so the complete video is not
loaded into memory.

## Requirements

- Python 3.11 or newer.
- `uv`.
- Internet access on first use to download model files, unless you configure a
  local model file where the plugin supports it.
- Enough disk space for the Python dependencies and model caches. Py-Feat
  depends on PyTorch and has a substantially larger dependency footprint than
  the lightweight video I/O layer.

## Install

From the project root, sync the pinned dependencies:

```sh
uv sync
```

Check that the command is available:

```sh
uv run face --help
```

All plugin dependencies are part of the project environment. You do not need
to install each plugin separately. The plugin models are typically fetched
when that plugin is first selected; the initial run can take longer and needs
network access.

## Run from the command line

The CLI accepts one or more video files and/or folders. You can use either
entry point:

```sh
uv run face [PLUGIN OPTIONS] VIDEO_OR_FOLDER ...
uv run python face.py [PLUGIN OPTIONS] VIDEO_OR_FOLDER ...
```

Examples:

```sh
# Run all registered plugins on one video
uv run face talk.mp4

# Run only MediaPipe and OpenCV, independently and sequentially
uv run face --mediapipe --opencv talk.mp4

# Run two plugins on two videos
uv run face --mediapipe --pyfeat talk.mp4 interview.avi

# Recursively scan a folder and run the selected plugins on each video
uv run face --opencv ./recordings

# Mix files and folders
uv run face --mediapipe talk.mp4 ./recordings
```

Available plugin options are:

| Option | Detector and quality signals |
| --- | --- |
| `--mediapipe` | MediaPipe Face Landmarker mesh; face size, sharpness, head pose, and landmark coverage. |
| `--opencv` | OpenCV YuNet; face size, five-point frontal alignment, sharpness, and movement. |
| `--insightface` | InsightFace SCRFD from the `buffalo_sc` pack; face size, frontal alignment, sharpness, and movement. |
| `--uniface` | UniFace SCRFD and eDifFIQA quality estimator, along with size, frontal alignment, sharpness, and movement. |
| `--deepface` | DeepFace RetinaFace through ONNX Runtime; face size, five-point frontal alignment, sharpness, confidence, and movement. |
| `--pyfeat` | Py-Feat RetinaFace and MobileFaceNet landmarks; face size, landmark-based frontal alignment and completeness, sharpness, confidence, and movement. |

If you specify one or more options, only those plugins run. If you do not
specify a plugin option, all registered plugins run. For each input video,
the CLI runs the selected plugins one at a time; it does not run plugins in
parallel. A plugin failure is reported and does not prevent the remaining
plugins from being attempted.

## Inputs and outputs

Supported video extensions are `.3gp`, `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`,
`.mp4`, `.mpeg`, `.mpg`, `.webm`, and `.wmv` (case-insensitive). Folder inputs
are searched recursively. Files discovered through folder inputs and explicit
file inputs are deduplicated.

For each successful plugin run, the selected JPEG is saved in the same folder
as its input video:

```text
<video-name>_<plugin>_HH:MM:SS.jpg
```

For example, running `--mediapipe --opencv` on `talk.mp4` might produce:

```text
talk_mediapipe_00:03:17.jpg
talk_opencv_00:02:52.jpg
```

The timestamp is the selected video's elapsed time, rounded down to seconds
for the filename. The CLI also prints the selected zero-based frame number,
timestamp, and output path. The image is the original-resolution decoded
frame, not the resized inference image used by some detectors.

If an output with the same path already exists, it may be replaced. In
particular, outputs are named to whole seconds and use the video filename
without its extension, so avoid processing same-stem videos into the same
directory if they could produce colliding names.

## Model files and cache configuration

Plugins download or use pretrained models. These environment variables
configure the model file or cache root:

| Variable | Purpose | Default |
| --- | --- | --- |
| `FACE_MEDIAPIPE_MODEL` | Path to a local MediaPipe `.task` model. | Downloaded under `~/.cache/face/models`. |
| `FACE_OPENCV_MODEL` | Path to a local YuNet `.onnx` model. | Downloaded under `~/.cache/face/models`. |
| `FACE_INSIGHTFACE_MODEL_ROOT` | InsightFace model cache root. | `~/.cache/face/insightface`. |
| `FACE_UNIFACE_MODEL_ROOT` | UniFace model cache root. | `~/.cache/face/uniface`. |
| `FACE_DEEPFACE_HOME` | DeepFace home/cache directory. | DeepFace's default home, `~/.deepface`. |

For example, in a POSIX shell:

```sh
export FACE_MEDIAPIPE_MODEL="$HOME/models/face_landmarker.task"
export FACE_OPENCV_MODEL="$HOME/models/face_detection_yunet.onnx"
export FACE_INSIGHTFACE_MODEL_ROOT="$HOME/models/insightface"
export FACE_UNIFACE_MODEL_ROOT="$HOME/models/uniface"
export FACE_DEEPFACE_HOME="$HOME/models/deepface"

uv run face --mediapipe --opencv talk.mp4
```

Py-Feat stores model files in Py-Feat's package resources directory and has no
plugin-specific cache variable in this application. Use `--pyfeat` explicitly
if you want to avoid initializing its larger PyTorch-based runtime during a
run that uses other plugins.

## How candidate frames are chosen

Each plugin works independently and returns the best acceptable face frame it
finds while scanning the video. Implementations combine some of the following
signals: face size (favoring neither distant nor excessively close faces),
face crop sharpness, head orientation based on detector landmarks or a face
mesh, visible/cropped facial features, detector confidence or learned face
quality, and motion between nearby frames. Plugins can use different
detectors, so their selected timestamps may differ. Landmark geometry is an
estimate of head orientation; it does not guarantee that the subject's eyes
are looking directly at the camera.

## Troubleshooting

- **`No supported video files found.`** Check that the input path exists and
  that the file extension is supported.
- **A plugin says it could not initialize a model.** Confirm network access,
  available disk space, and that its cache directory is writable. For
  MediaPipe or YuNet, you can configure a local model with the corresponding
  environment variable above.
- **A plugin reports that no face met the quality criteria.** It may not have
  detected a face, or all detections may have been too small/large, clipped,
  blurry, insufficiently frontal, or otherwise unsuitable. Try another
  plugin or inspect the source video.
- **The command exits with a nonzero status.** One or more video/plugin runs
  failed. Read the error output; successful results from other runs are still
  saved.
- **Py-Feat takes a long time or uses more resources on first use.** Its
  PyTorch runtime and model files are larger than the other plugins. Run only
  `--pyfeat` when you need that detector, and process videos sequentially as
  the CLI does.

## Model terms and intended use

This project is intended for non-commercial research. Model code and model
weights can have different license terms; installing this project does not
grant rights to use or redistribute pretrained weights. In particular,
InsightFace SCRFD weights and other detector weights have separate restrictions,
and Py-Feat documents unresolved dataset and weight redistribution terms.
Review the model providers' notices before downloading, using, or redistributing
their weights. See the [README](README.md) for plugin-specific attribution and
links.

## Run the tests

```sh
uv run python -m unittest discover -s tests -v
```
