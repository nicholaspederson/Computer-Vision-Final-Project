# On-Screen Gaze Error on Known Targets

This local OpenCV experiment measures how far a webcam-based gaze estimate is from known on-screen targets. The main view keeps 25 targets visible across a 5×5 grid, including points near the screen edges; one target is highlighted at a time, and the participant looks at it while the app logs the Euclidean pixel error between the target center and the estimated gaze point. Eye images are extracted with MediaPipe Face Mesh. A shallow CNN is trained on the user's own labeled webcam images, following the 4×4 collection workflow and grayscale eye-image regression method described in `webcamCNNgazeEstimate.pdf`.

The primary measures are mean, median, and 95th-percentile gaze error in pixels, plus error as a percentage of the target area's diagonal and per-target median error. The ETH-XGaze gaze estimator and 3DDFA head-pose gate have been removed from the live path. No pretrained gaze weights are included or required.

## Requirements

- Python 3.9–3.12 (Python 3.12 recommended)
- A webcam and a display
- MediaPipe 0.10.21 is the newest available release compatible with this project's legacy Face Mesh API. Its macOS Apple Silicon wheel supports Python through 3.12.

Create a Python 3.12 environment and install the project dependencies:

```bash
python3.12 -m venv ../computerVision312
source ../computerVision312/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements pin MediaPipe 0.10.x because this project uses its Face Mesh API. Python 3.13+ and MediaPipe 0.10.30+ are not compatible with this dependency set and API.

## Collect and train your model

You need to collect your own data for the webcam, lighting, and seating position where you will run the demo. No separate dataset or trained model download is needed.

1. Capture the 16 screen-grid positions. The default holds each target for five seconds, waits half a second for gaze to settle, then saves one valid eye crop every 0.1 seconds:

   ```bash
   python3 collect_gaze_data.py
   ```

   The collector uses the first detected display and webcam index `0`. Keep your head and camera position steady, follow each red dot with your eyes, and ensure the right eye is clearly lit. Press `Q` or `Esc` to stop early. Options include `--camera`, `--output`, `--duration`, `--interval`, and `--settle`. New collection sessions are saved alongside existing sessions rather than overwriting them.

2. Train and save the best validation checkpoint:

   ```bash
   python3 train_gaze_model.py
   ```

   Training expects at least two usable images in each of the 16 `grid_<row>_<column>` folders. When multiple complete collection sessions are available, it holds out the latest session for validation, selects the training duration, and then retrains on all sessions. With fewer than two complete sessions it falls back to a per-grid image split and warns that validation may be optimistic. The model uses normalized cell-center targets, mean-squared error, and Adam. The default checkpoint is `output/gaze_cnn.pt`.

3. Run the known-target measurement:

   ```bash
   python3 gaze_control.py
   ```

   To use a non-default model path, pass `--model path/to/gaze_cnn.pt`.

The network uses 256×256 grayscale eye crops, three convolution/max-pooling blocks (32, 64, and 128 filters), 128- and 64-unit dense layers, and a two-coordinate regression output. Adaptive average pooling keeps the dense layer compact enough for webcam inference. Collecting additional sessions under varied natural lighting and gaze positions can improve robustness. The validation score is not a guarantee of screen-coordinate accuracy on new sessions.

## Controls

- `C`: Start the 5×5 personalized screen calibration
- `N`: Advance to the next highlighted target
- `R`: Reset the target sequence as a new trial
- `V`: Toggle screen recording
- `Esc`: Quit

Press `C` before measurement to calibrate the gaze-to-screen mapping against all 25 points. The quadratic calibration uses the median estimate collected at each point to reduce frame-to-frame noise, and is saved as `output/cnn_calibration.npz`. Existing affine calibration files are loaded compatibly; run the new calibration to replace them. The app waits `--settle-seconds` (default 0.5) after each target change, then writes one row per gaze update to `data/gaze_accuracy.csv`. Rows include trial/fixation IDs, the active target and gaze coordinates, validity, inference time, pixel error, and target-field-diagonal percentage. Invalid gaze updates are logged without an error value. Use `N` after each fixation so samples are compared with the target the participant was asked to look at.

The 5×5 calibration is optional but recommended for a participant-specific screen mapping. The accuracy view now tests all 25 screen regions, including near the edges. Calibration is not a substitute for held-out measurements; report how calibration and test samples were collected.

Any remaining 3DDFA files under `weights/` are legacy assets and are not loaded by the webcam-CNN workflow.

Summarize gaze error and save the per-target figure:

```bash
python3 analysis.py data/gaze_accuracy.csv --figure output/target_error.png
```

Run the focused checks:

```bash
python3 -m unittest
```
