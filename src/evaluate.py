"""Reconstruction-error analysis, threshold calibration, and visualisation."""

import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import config


def compute_reconstruction_errors(model: nn.Module, dataloader: DataLoader) -> np.ndarray:
    """Return per-window MSE between input and reconstruction."""
    device = next(model.parameters()).device
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            output = model(batch)
            mse = ((output - batch) ** 2).mean(dim=(1, 2))
            errors.extend(mse.cpu().numpy())
    return np.array(errors)


def calibrate_threshold(errors: np.ndarray, percentile: int = None) -> float:
    """Return the reconstruction error at the given percentile."""
    percentile = percentile or config.THRESHOLD_PERCENTILE
    threshold = float(np.percentile(errors, percentile))

    threshold_path = config.ARTIFACTS_DIR / "threshold.json"
    threshold_path.write_text(json.dumps({"threshold": threshold, "percentile": percentile}))
    print(f"Threshold ({percentile}th percentile): {threshold:.6f} — saved to {threshold_path}")
    return threshold


def classify_windows(errors: np.ndarray, threshold: float) -> np.ndarray:
    """Return binary array: 1 = anomaly, 0 = normal."""
    return (errors > threshold).astype(int)


def plot_error_distribution(errors: np.ndarray, threshold: float) -> None:
    """Save a histogram of reconstruction errors with a vertical threshold line."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(errors, bins=100, color="steelblue", alpha=0.8, label="Reconstruction error")
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("MSE")
    ax.set_ylabel("Count")
    ax.set_title("Reconstruction Error Distribution")
    ax.legend()
    fig.tight_layout()
    out = config.ARTIFACTS_DIR / "error_distribution.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Error distribution plot saved to {out}")


def plot_anomaly_timeline(errors: np.ndarray, threshold: float) -> None:
    """Save a line chart of errors over time with anomaly regions shaded red."""
    flags = errors > threshold
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(errors, color="steelblue", linewidth=0.8, label="Reconstruction error")
    ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.4f}")

    # Shade anomaly regions
    in_anomaly = False
    start_idx = 0
    for i, flag in enumerate(flags):
        if flag and not in_anomaly:
            start_idx = i
            in_anomaly = True
        elif not flag and in_anomaly:
            ax.axvspan(start_idx, i, color="red", alpha=0.2)
            in_anomaly = False
    if in_anomaly:
        ax.axvspan(start_idx, len(flags), color="red", alpha=0.2)

    ax.set_xlabel("Window index")
    ax.set_ylabel("MSE")
    ax.set_title("Anomaly Timeline")
    ax.legend()
    fig.tight_layout()
    out = config.ARTIFACTS_DIR / "anomaly_timeline.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Anomaly timeline saved to {out}")


def evaluate(csv_path: str | Path = None, labels: Optional[np.ndarray] = None) -> None:
    """Full evaluation pipeline: load model, compute errors, save plots."""
    from src.dataset import SensorDataset, load_and_preprocess, load_with_labels, _is_can_bus_format
    from src.model import LSTMAutoencoder

    if csv_path is None:
        candidates = (
            list((config.DATA_DIR / "raw").glob("*.csv")) +
            list(config.DATASET_DIR.glob("*.csv"))
        )
        if not candidates:
            raise FileNotFoundError("No CSV found in data/raw/ or dataset/.")
        # For evaluation prefer attack files (they have labels)
        attack_files = [p for p in candidates if any(
            kw in p.stem.lower() for kw in ("dos", "fuzzy", "rpm", "gear", "attack")
        )]
        csv_path = attack_files[0] if attack_files else candidates[0]
        print(f"Evaluating on: {csv_path}")

    csv_path = Path(csv_path)

    # If KAIST format, load with ground-truth labels
    if _is_can_bus_format(csv_path) and labels is None:
        scaled_data, labels_all, _ = load_with_labels(csv_path)
        scaled_data_eval = scaled_data
        # Align labels to windows (each window flag = majority label of its frames)
        from src.dataset import SensorDataset as _DS
        tmp_ds = _DS(scaled_data_eval)
        window_labels = []
        for idx in range(len(tmp_ds)):
            start = tmp_ds.indices[idx]
            end = start + config.WINDOW_SIZE
            majority = int(labels_all[start:end].mean() >= 0.5)
            window_labels.append(majority)
        labels = np.array(window_labels)
    else:
        scaled_data_eval, _ = load_and_preprocess(csv_path)

    n_features = scaled_data_eval.shape[1]
    dataset = SensorDataset(scaled_data_eval)
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMAutoencoder(input_size=n_features).to(device)
    model_path = config.MODEL_DIR / "lstm_autoencoder.pt"
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Loaded model from {model_path}")

    errors = compute_reconstruction_errors(model, loader)
    threshold = calibrate_threshold(errors)
    flags = classify_windows(errors, threshold)

    anomaly_rate = flags.mean() * 100
    print(f"Anomaly rate: {anomaly_rate:.1f}%  ({flags.sum()} / {len(flags)} windows)")

    plot_error_distribution(errors, threshold)
    plot_anomaly_timeline(errors, threshold)

    # Optional: print precision/recall/F1 if ground truth is provided
    if labels is not None:
        from sklearn.metrics import classification_report
        print("\nClassification report (ground truth provided):")
        print(classification_report(labels, flags, target_names=["Normal", "Anomaly"]))


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate(csv_arg)
