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
- Move the mouse to an edge threshold to pan in any mode; in gaze modes, mouse panning takes priority while the pointer is at an edge.

## Data and Logging

The application writes timestamped frame and event records to `data/trials.csv` by default. Calibration is saved to `output/calibration.npz`. Screen recordings are saved to `output/` when toggled with `V`. Use consistent routes and starting viewport positions when comparing modes.

Summarize trials:

```bash
python3 analysis.py data/trials.csv --figure output/comparison.png
```

## Vision Method Status

The included live estimate runs the supplied ETH-XGaze and 3DDFA_V2 checkpoints locally:

- `ckpt/epoch_24_ckpt.pth.tar` provides the ETH-XGaze ResNet-50 gaze estimate.
- `weights/resnet22.onnx` provides 3DDFA_V2 3DMM parameters and head-pose estimation.
- OpenCV Haar detection supplies the face box used for both model crops.

The ETH-XGaze normalization is based on the released normalization code and a webcam-sized camera matrix because no calibrated camera intrinsics file is supplied. The head-pose result and gaze estimate should therefore be treated as proof-of-concept estimates until calibration with the actual webcam is complete.

The plan's key contribution is the separate calibration and control implementation:

- affine/ridge gaze-to-screen mapping in `calibration.py`
- dwell, ramp, edge-zone, and pose-gate policy in `gaze_control.py`
- matched target routes and CSV events in `trial_controller.py`
- held-out-capable metrics and a comparison figure in `analysis.py`

All image capture and inference remain local.