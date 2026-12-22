# Webcam Gaze Estimation and Edge Panning

This project uses a webcam and a model trained on your own eye images to estimate gaze. The OpenCV app has two modes:

- **Target measurement:** follow known targets on a 5×5 grid while the app records gaze error.
- **Map panning:** pan a bounded demonstration map by moving the mouse or your gaze to a viewport edge.

The app does not scroll other applications or control the desktop. It uses MediaPipe Face Mesh to locate the right eye and a small CNN to estimate normalized screen coordinates. No pretrained gaze weights are included or required.

## Requirements and setup

- Python 3.9–3.12 (Python 3.12 recommended)
- A webcam and display
- MediaPipe 0.10.21, which supports the legacy Face Mesh API used here

From the project directory, create and activate a Python 3.12 environment, then install dependencies:

```bash
python3.12 -m venv ../computerVision312
source ../computerVision312/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.13+ and MediaPipe 0.10.30+ are not compatible with this project's current dependency set and Face Mesh API.

## Typical workflow

### 1. Collect your eye-image data

Collect data using the same webcam, lighting, seating position, and camera framing you will use for the app:

```bash
python collect_gaze_data.py
```

The collector uses webcam index `0` and the primary display by default. It presents 16 targets in a 4×4 grid, waits 0.5 seconds after each target appears, then saves a right-eye crop every 0.1 seconds for five seconds. Keep your head steady, follow the red dot with your eyes, and make sure your right eye is clearly lit. Press `Q` or `Esc` to stop.

Options:

```text
--camera INDEX       Webcam index (default: 0)
--output DIRECTORY   Image dataset directory (default: data/gaze_dataset)
--duration SECONDS   Time per target (default: 5)
--interval SECONDS   Minimum time between saved images (default: 0.1)
--settle SECONDS     Wait before saving images (default: 0.5)
```

Images are stored in `grid_<row>_<column>` folders. Each run gets a new session ID; new sessions are added without replacing earlier images.

### 2. Train the gaze model

```bash
python train_gaze_model.py
```

Training expects at least two readable images in each of the 16 grid folders. If at least two complete collection sessions are available, the latest complete session is held out to select the training duration, then the model is retrained using all sessions. Otherwise, training uses a per-grid image split and warns that its validation score may be optimistic. The model is saved to `output/gaze_cnn.pt`.

Options:

```text
--data DIRECTORY       Dataset directory (default: data/gaze_dataset)
--model PATH           Model output path (default: output/gaze_cnn.pt)
--epochs COUNT         Maximum training epochs (default: 50)
--batch-size COUNT     Batch size (default: 32)
--learning-rate RATE   Adam learning rate (default: 0.001)
```

Validation error is not a guarantee of screen-coordinate accuracy on a new session.

### 3. Start the app

```bash
python gaze_control.py
```

The app starts in target-measurement mode. It loads `output/gaze_cnn.pt` and, if present, `output/cnn_calibration.npz`.

Options:

```text
--camera INDEX              Webcam index (default: 0)
--model PATH                Trained model (default: output/gaze_cnn.pt)
--update-hz RATE            Gaze-estimation update rate (default: 8)
--calibration-seconds SEC   Time per calibration target (default: 1)
--settle-seconds SEC        Wait after target changes before logging (default: 0.5)
--trial-log PATH            CSV log path (default: data/gaze_accuracy.csv)
--output DIRECTORY          Calibration and recording directory (default: output)
--record                    Start screen recording immediately
```

The CSV log is appended to if it already exists. Choose a new `--trial-log` path when you want to keep a run separate.

## Target-measurement mode

The upper area displays all 25 known targets in a 5×5 grid. Look at the highlighted target. The app maps the CNN estimate to screen coordinates and records pixel error after the settling interval.

Before measuring, press `C` to calibrate the gaze-to-screen mapping. Follow each of the 25 calibration points as it appears. Calibration uses median gaze estimates per target and saves the fitted quadratic mapping to `output/cnn_calibration.npz`. All targets need valid estimates; if calibration is incomplete, press `C` to retry. Older affine calibration files can still be loaded, but press `C` to replace one with a new quadratic calibration.

Controls:

| Key | Action |
| --- | --- |
| `C` | Start or retry the 5×5 gaze calibration |
| `N` | Advance to the next target after a fixation |
| `R` | Reset the target sequence as a new trial |
| `P` | Switch to map-panning mode |
| `V` | Toggle screen recording |
| `Esc` | Quit |

After each target change, wait for the settle countdown, look at the highlighted point, then press `N` when ready to advance. `R` starts a new trial at the first target. The app logs gaze coordinates, target coordinates, validity, inference time, pixel error, and error as a percentage of the target-area diagonal to `data/gaze_accuracy.csv`. Invalid gaze updates are logged without an error value. Target-error logging is paused while panning.

Summarize a run and create a per-target figure:

```bash
python analysis.py data/gaze_accuracy.csv --figure output/target_error.png
```

The summary reports mean, median, 95th-percentile, and per-target errors. For a useful comparison, advance through all targets and collect a fresh measurement run after calibration.

## Map-panning mode

Press `P` to switch from target measurement to the bounded demonstration map; press `P` again to return. The viewport is 1440×540 pixels and moves over a 2400×1600-pixel map.

Move either the mouse pointer or your gaze to a viewport edge to pan. The trigger band starts 10 pixels inside each edge and extends up to 50 pixels outside the viewport. If mouse and gaze are both in an edge band, mouse input takes priority. The map pans at a constant 420 pixels per second and stops at its boundaries.

**There is currently no dwell delay, speed ramp, or head-pose gate in this mode.** Gaze panning starts as soon as the gaze estimate enters an edge band. Press `P` to return to target measurement; this restarts the target's settling interval. Calibration and target-error logging do not run while panning. `V` and `Esc` work in either mode.

## Recording and outputs

- `data/gaze_dataset/`: collected right-eye images, grouped by grid cell
- `output/gaze_cnn.pt`: trained gaze model
- `output/cnn_calibration.npz`: personalized quadratic screen mapping
- `data/gaze_accuracy.csv`: target-measurement log
- `output/recording_<timestamp>.avi`: screen recording when recording is enabled
- `output/target_error.png`: analysis figure

Press `V` to start or stop recording during a run. Use `--record` to start recording immediately. Keep recordings and logs from different sessions separate when comparing changes.

## Tests

Run the focused project tests:

```bash
python -m unittest -v test_project
```
