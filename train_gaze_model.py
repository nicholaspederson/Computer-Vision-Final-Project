"""Train the webcam-CNN gaze regressor from collected 4x4 eye-image folders."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from gaze_model import GazeCNN, IMAGE_SIZE, grid_target


GRID_FOLDER = re.compile(r"grid_(\d+)_(\d+)$")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def _load_dataset_with_sessions(
    dataset_dir: Path,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load eye crops, grid targets, and collection-session identifiers."""
    images: list[np.ndarray] = []
    targets: list[tuple[float, float]] = []
    session_ids: list[str] = []
    cell_counts: dict[tuple[int, int], int] = {}
    for cell_dir in sorted(dataset_dir.iterdir()):
        if not cell_dir.is_dir():
            continue
        match = GRID_FOLDER.fullmatch(cell_dir.name)
        if match is None:
            continue
        row, column = (int(value) for value in match.groups())
        target = grid_target(row, column)
        cell_counts[(row, column)] = 0
        for image_path in sorted(cell_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Could not read dataset image: {image_path}")
            if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
                image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            images.append(image.astype(np.float32) / 255.0)
            targets.append(target)
            session_ids.append(image_path.stem.split("_eye_", 1)[0])
            cell_counts[(row, column)] += 1

    expected_cells = {(row, column) for row in range(4) for column in range(4)}
    missing_cells = sorted(expected_cells - cell_counts.keys())
    underfilled_cells = sorted(cell for cell, count in cell_counts.items() if count < 2)
    if missing_cells or underfilled_cells:
        raise ValueError(
            "Each of the 16 grid folders must contain at least two images; "
            f"missing={missing_cells}, underfilled={underfilled_cells}"
        )
    if len(images) < 32:
        raise ValueError(
            f"Need at least 32 readable images across grid_{{row}}_{{column}} folders; "
            f"found {len(images)} in {dataset_dir}"
        )
    image_tensor = torch.from_numpy(np.stack(images)[:, np.newaxis, :, :])
    target_tensor = torch.tensor(targets, dtype=torch.float32)
    return image_tensor, target_tensor, session_ids


def load_dataset(dataset_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load grayscale eye crops and derive normalized targets from grid folder names."""
    images, targets, _ = _load_dataset_with_sessions(dataset_dir)
    return images, targets


def split_training_validation(
    targets: torch.Tensor,
    session_ids: list[str],
    generator: torch.Generator,
) -> tuple[list[int], list[int], bool]:
    """Hold out a complete collection session when one covers every target."""
    if len(targets) != len(session_ids):
        raise ValueError("Each image target must have a matching collection session")

    all_targets = {tuple(float(value) for value in target) for target in targets.tolist()}
    targets_by_session: dict[str, set[tuple[float, ...]]] = {}
    for session_id, target in zip(session_ids, targets.tolist()):
        targets_by_session.setdefault(session_id, set()).add(
            tuple(float(value) for value in target)
        )
    complete_sessions = sorted(
        session_id
        for session_id, session_targets in targets_by_session.items()
        if session_targets == all_targets
    )
    if len(complete_sessions) >= 2:
        validation_session = complete_sessions[-1]
        training_indices = [
            index for index, session_id in enumerate(session_ids)
            if session_id != validation_session
        ]
        validation_indices = [
            index for index, session_id in enumerate(session_ids)
            if session_id == validation_session
        ]
        return training_indices, validation_indices, True

    training_indices: list[int] = []
    validation_indices: list[int] = []
    for target in torch.unique(targets, dim=0):
        cell_indices = torch.nonzero(torch.all(targets == target, dim=1)).flatten()
        cell_indices = cell_indices[torch.randperm(len(cell_indices), generator=generator)]
        validation_count = max(1, round(len(cell_indices) * 0.2))
        validation_indices.extend(cell_indices[:validation_count].tolist())
        training_indices.extend(cell_indices[validation_count:].tolist())
    return training_indices, validation_indices, False


def train(
    dataset_dir: Path,
    model_path: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    """Select training duration on a held-out session, then train on all sessions."""
    images, targets, session_ids = _load_dataset_with_sessions(dataset_dir)
    dataset = TensorDataset(images, targets)
    generator = torch.Generator().manual_seed(42)
    training_indices, validation_indices, session_split = split_training_validation(
        targets, session_ids, generator
    )
    if session_split:
        print("Validation: holding out the latest complete collection session.")
    else:
        print(
            "Warning: fewer than two complete collection sessions; "
            "using a per-target image split that may overestimate generalization."
        )
    training_data = Subset(dataset, training_indices)
    validation_data = Subset(dataset, validation_indices)
    training_size, validation_size = len(training_data), len(validation_data)
    training_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=batch_size)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = GazeCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    best_validation_loss = float("inf")
    best_epoch = 0
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        training_loss = 0.0
        for batch_images, batch_targets in training_loader:
            batch_images, batch_targets = batch_images.to(device), batch_targets.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch_images), batch_targets)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * len(batch_images)

        model.eval()
        validation_loss = 0.0
        with torch.inference_mode():
            for batch_images, batch_targets in validation_loader:
                batch_images, batch_targets = batch_images.to(device), batch_targets.to(device)
                validation_loss += loss_function(model(batch_images), batch_targets).item() * len(batch_images)
        training_loss /= training_size
        validation_loss /= validation_size
        print(
            f"Epoch {epoch + 1:02d}/{epochs}: "
            f"train MSE={training_loss:.5f}, validation MSE={validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "image_size": IMAGE_SIZE,
                    "input_channels": 1,
                    "target": "normalized_screen_xy",
                    "validation_mse": validation_loss,
                },
                model_path,
            )

    full_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = GazeCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    print(f"Retraining on all {len(dataset)} images for {best_epoch} selected epochs.")
    for _ in range(best_epoch):
        model.train()
        for batch_images, batch_targets in full_loader:
            batch_images, batch_targets = batch_images.to(device), batch_targets.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch_images), batch_targets)
            loss.backward()
            optimizer.step()

    torch.save(
        {
            "model_state": model.state_dict(),
            "image_size": IMAGE_SIZE,
            "input_channels": 1,
            "target": "normalized_screen_xy",
            "validation_mse": best_validation_loss,
        },
        model_path,
    )
    print(f"Best validation MSE: {best_validation_loss:.5f}")
    print(f"Saved trained model to {model_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/gaze_dataset"))
    parser.add_argument("--model", type=Path, default=Path("output/gaze_cnn.pt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("--epochs and --batch-size must be positive and --learning-rate must be greater than zero")
    train(args.data, args.model, args.epochs, args.batch_size, args.learning_rate)


if __name__ == "__main__":
    main()
