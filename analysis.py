"""Summarize on-screen gaze error from known-target trials."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def read_log(path: Path) -> list[dict[str, str]]:
    """Load CSV records as dictionaries keyed by the log's column names."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows: list[dict[str, str]]) -> dict[str, object]:
    """Compute overall and per-target pixel-error summaries from valid frames."""
    errors: list[float] = []
    screen_percentages: list[float] = []
    per_target: dict[str, list[float]] = defaultdict(list)
    per_fixation: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        try:
            if row.get("event") != "frame" or not row.get("error_px"):
                continue
            error = float(row["error_px"])
            if not np.isfinite(error):
                continue
            target_index = int(row["target_index"]) + 1
            errors.append(error)
            per_target[f"T{target_index}"].append(error)
            fixation = (row["trial"], row["fixation"])
            per_fixation[fixation].append(error)
            if row.get("error_screen_pct"):
                percentage = float(row["error_screen_pct"])
                if np.isfinite(percentage):
                    screen_percentages.append(percentage)
        except (KeyError, ValueError):
            continue

    fixation_medians = [
        float(np.median(values)) for values in per_fixation.values()
    ]
    return {
        "valid_samples": len(errors),
        "fixations": len(fixation_medians),
        "mean_error_px": float(np.mean(errors)) if errors else 0.0,
        "median_error_px": float(np.median(errors)) if errors else 0.0,
        "p95_error_px": float(np.percentile(errors, 95)) if errors else 0.0,
        "median_fixation_error_px": (
            float(np.median(fixation_medians)) if fixation_medians else 0.0
        ),
        "median_screen_error_pct": (
            float(np.median(screen_percentages)) if screen_percentages else 0.0
        ),
        "per_target_median_px": {
            target: float(np.median(values))
            for target, values in sorted(per_target.items())
        },
    }


def make_figure(summary: dict[str, object], output: Path) -> None:
    """Write a bar chart of median on-screen error for each target."""
    per_target = summary["per_target_median_px"]
    assert isinstance(per_target, dict)
    names = list(per_target)
    canvas = np.full((500, 900, 3), 245, dtype=np.uint8)
    cv2.putText(
        canvas, "Median Gaze Error by Known Target", (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2,
    )
    if not names:
        cv2.putText(
            canvas, "No valid gaze samples found",
            (250, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2,
        )
    else:
        max_value = max([float(per_target[name]) for name in names] + [1.0])
        chart_y = 420
        chart_h = 300
        gap = 820 / (len(names) + 1)
        bar_half_width = max(6, min(24, int(gap * 0.3)))
        for index, name in enumerate(names):
            value = float(per_target[name])
            x = int(40 + gap * (index + 1))
            bar_height = int(value / max_value * chart_h)
            cv2.rectangle(
                canvas,
                (x - bar_half_width, chart_y - bar_height),
                (x + bar_half_width, chart_y),
                (80, 150, 220), -1,
            )
            value_label = f"{value:.0f}px"
            value_font_scale = 0.38
            value_label_width = cv2.getTextSize(
                value_label, cv2.FONT_HERSHEY_SIMPLEX, value_font_scale, 1
            )[0][0]
            available_label_width = max(1, int(gap) - 4)
            if value_label_width > available_label_width:
                value_font_scale *= available_label_width / value_label_width
                value_label_width = cv2.getTextSize(
                    value_label, cv2.FONT_HERSHEY_SIMPLEX, value_font_scale, 1
                )[0][0]
            cv2.putText(
                canvas,
                value_label,
                (x - value_label_width // 2, chart_y - bar_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                value_font_scale,
                (30, 30, 30),
                1,
            )
            name_width = cv2.getTextSize(
                name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
            )[0][0]
            cv2.putText(
                canvas, name, (x - name_width // 2, 455),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"Could not write error summary figure: {output}")


def main() -> None:
    """Print error statistics and save a per-target comparison figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("log", nargs="?", default="data/gaze_accuracy.csv")
    parser.add_argument("--figure", default="output/target_error.png")
    args = parser.parse_args()
    summary = summarize(read_log(Path(args.log)))
    print(f"Valid gaze samples: {summary['valid_samples']}")
    print(f"Mean error: {summary['mean_error_px']:.1f} px")
    print(f"Median error: {summary['median_error_px']:.1f} px")
    print(f"95th percentile error: {summary['p95_error_px']:.1f} px")
    print(f"Fixations: {summary['fixations']}")
    print(f"Median fixation error: {summary['median_fixation_error_px']:.1f} px")
    print(f"Median error: {summary['median_screen_error_pct']:.2f}% of target-area diagonal")
    print("Median error by target:")
    per_target = summary["per_target_median_px"]
    assert isinstance(per_target, dict)
    for target, error in per_target.items():
        print(f"  {target}: {error:.1f} px")
    make_figure(summary, Path(args.figure))


if __name__ == "__main__":
    main()
