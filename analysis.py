"""Summarize timestamped trial logs into console metrics and a comparison figure."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


MODE_NAMES = {1: "mouse", 2: "direct_gaze", 3: "dwell_ramp", 4: "dwell_ramp_pose"}


def read_log(path: Path) -> list[dict[str, str]]:
    """Load CSV records as dictionaries keyed by the log's column names."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    """Compute frame, panning, inference, and trial-event metrics by control mode."""
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        try:
            grouped[int(row["mode"])].append(row)
        except (KeyError, ValueError):
            continue

    summary: dict[str, dict[str, float]] = {}
    for mode, group in grouped.items():
        latencies = [float(r["inference_ms"]) for r in group if r["inference_ms"]]
        pan_rows = [r for r in group if r["pan_active"].lower() == "true"]
        frame_count = len(group)
        success_times = []
        successes = 0
        failures = 0
        # Trial event rows are logged without a mode, so these event totals currently
        # cover the entire CSV and are repeated for each mode's summary.
        for row in rows:
            if row["event"].startswith("success"):
                successes += 1
                success_times.append(float(row["elapsed_s"]))
            elif row["event"] in ("incorrect_select", "trial_timeout"):
                failures += 1

        summary[MODE_NAMES.get(mode, str(mode))] = {
            "frames": float(frame_count),
            "pan_activations": float(len(pan_rows)),
            "median_inference_ms": float(np.median(latencies)) if latencies else 0.0,
            "p95_inference_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "successes": float(successes),
            "failures": float(failures),
            "median_completion_s": float(np.median(success_times)) if success_times else 0.0,
        }
    return summary


def make_figure(summary: dict[str, dict[str, float]], output: Path) -> None:
    """Write a bar chart comparing median completion time for each summarized mode."""
    names = list(summary)
    if not names:
        return
    completion = [summary[n]["median_completion_s"] for n in names]
    canvas = np.full((500, 900, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, "Gaze Control Policy Comparison", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    max_value = max(completion + [1.0])
    chart_y = 420
    chart_h = 300
    gap = 900 / max(1, len(names) + 1)
    for i, name in enumerate(names):
        x = int(gap * (i + 1))
        h = int(completion[i] / max_value * chart_h)
        cv2.rectangle(canvas, (x - 55, chart_y - h), (x + 55, chart_y), (80, 150, 220), -1)
        cv2.putText(canvas, f"{completion[i]:.1f}s", (x - 35, chart_y - h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
        cv2.putText(canvas, name, (x - 55, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1)
    cv2.imwrite(str(output), canvas)


def main() -> None:
    """Read the selected CSV, print its metrics, and save the comparison figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("log", nargs="?", default="data/trials.csv")
    parser.add_argument("--figure", default="output/comparison.png")
    args = parser.parse_args()
    summary = summarize(read_log(Path(args.log)))
    for name, metrics in summary.items():
        print(name)
        for key, value in metrics.items():
            print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")
    figure = Path(args.figure)
    figure.parent.mkdir(parents=True, exist_ok=True)
    make_figure(summary, figure)


if __name__ == "__main__":
    main()
