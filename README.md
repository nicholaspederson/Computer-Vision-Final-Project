# Gaze-Driven Edge Panning for an RTS-Style Map

This project is a local OpenCV desktop demo that compares mouse edge scrolling with pupil-based gaze edge scrolling on a bounded 2D map. It includes grid calibration, direct gaze, dwell-and-speed ramp, optional head-pose gating, target trials, CSV logging, and screen recording.

## Requirements

- macOS or another desktop platform with Python 3.9+
- A webcam
- OpenCV and NumPy

```bash
python3 -m pip install -r requirements.txt
```

## Run

From this directory:

```bash
python3 gaze_control.py
```

Useful options:

```bash
python3 gaze_control.py --camera 0 --edge-zone 90 --dwell 0.35 --ramp 0.80 --update-hz 8
```

## Controls

- `1`: Mouse-at-edge baseline
- `2`: Direct gaze edge scrolling
- `3`: Dwell/ramped gaze scrolling
- `4`: Dwell/ramp with a calibrated head-pose gate
- `C`: Start the 3 x 3 gaze calibration
- `R`: Reset the trial
- `N`: Advance to the next target
- `V`: Toggle screen recording
- Left click: Select a visible target
- `Esc`: Quit

## Data and Logging

The application writes timestamped frame and event records to `data/trials.csv` by default. Calibration is saved to `output/calibration.npz`. Screen recordings are saved to `output/` when toggled with `V`. Use consistent routes and starting viewport positions when comparing modes.

Summarize trials:

```bash
python3 analysis.py data/trials.csv --figure output/comparison.png
```

## Vision Method Status

The included live estimate is an explicitly labeled OpenCV Haar/pupil fallback. It is suitable for smoke testing and directional development, not as a claim of ETH-XGaze/3DDFA accuracy. The project structure distinguishes the published-method stage from the control-policy layer: replace `OpenCVEstimator` in `vision.py` with released ETH-XGaze and 3DDFA_V2 adapters once their checkpoints and licensed dependencies are available.

The plan's key contribution is the separate calibration and control implementation:

- affine/ridge gaze-to-screen mapping in `calibration.py`
- dwell, ramp, edge-zone, and pose-gate policy in `gaze_control.py`
- matched target routes and CSV events in `trial_controller.py`
- held-out-capable metrics and a comparison figure in `analysis.py`

All image capture and inference remain local.