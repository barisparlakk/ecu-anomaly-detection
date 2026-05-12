"""
Comprehensive model evaluation — generates all performance plots:
  - Training & validation loss curves
  - Reconstruction error distribution (per attack type)
  - ROC curves (per attack type + combined)
  - Precision-Recall curves
  - Confusion matrices
  - Metrics summary bar chart
"""

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report,
    f1_score, precision_score, recall_score, accuracy_score,
)
from torch.utils.data import DataLoader

from src.config import config
from src.dataset import SensorDataset, load_with_labels
from src.model import LSTMAutoencoder

# ── Style ─────────────────────────────────────────────────────────────────────
DARK_BG   = "#0f1117"
PANEL_BG  = "#1e293b"
GRID_COL  = "#1e293b"
TEXT_COL  = "#e2e8f0"
MUTED     = "#64748b"
BLUE      = "#38bdf8"
GREEN     = "#22c55e"
RED       = "#ef4444"
AMBER     = "#f59e0b"
PURPLE    = "#a78bfa"
TEAL      = "#2dd4bf"

ATTACK_COLORS = {
    "DoS":   RED,
    "Fuzzy": AMBER,
    "RPM":   PURPLE,
    "Gear":  TEAL,
}

DATASET_MAP = {
    "DoS":   "DoS_dataset.csv",
    "Fuzzy": "Fuzzy_dataset.csv",
    "RPM":   "RPM_dataset.csv",
    "Gear":  "gear_dataset.csv",
}


def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.spines[:].set_color(GRID_COL)
    ax.grid(color=GRID_COL, linewidth=0.6)
    if title:  ax.set_title(title, color=TEXT_COL, fontsize=11, fontweight="bold", pad=8)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)


def _save(fig, name):
    path = config.ARTIFACTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 1. Loss curves ─────────────────────────────────────────────────────────────
def plot_loss_curves():
    train_losses = json.loads((config.ARTIFACTS_DIR / "train_loss.json").read_text())
    val_losses   = json.loads((config.ARTIFACTS_DIR / "val_loss.json").read_text())
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=DARK_BG)
    _style_ax(ax, "Training & Validation Loss", "Epoch", "MSE Loss")
    ax.plot(epochs, train_losses, color=BLUE,  linewidth=2,   label="Train loss")
    ax.plot(epochs, val_losses,   color=AMBER, linewidth=2,   label="Val loss")
    ax.fill_between(epochs, train_losses, val_losses, alpha=0.08, color=BLUE)
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)
    best_epoch = int(np.argmin(val_losses)) + 1
    best_val   = min(val_losses)
    ax.axvline(best_epoch, color=GREEN, linestyle="--", linewidth=1, alpha=0.6)
    ax.annotate(f"Best val {best_val:.4f}\n@ epoch {best_epoch}",
                xy=(best_epoch, best_val),
                xytext=(best_epoch + 1, best_val * 1.4),
                color=GREEN, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.8))
    fig.tight_layout()
    _save(fig, "01_loss_curves.png")


# ── 2. Load model + run inference on one dataset ───────────────────────────────
def _get_window_errors_and_labels(csv_path, model, device):
    """Return (errors, window_labels) for a KAIST dataset file."""
    scaled, frame_labels, _ = load_with_labels(csv_path)

    dataset = SensorDataset(scaled)
    loader  = DataLoader(dataset, batch_size=512, shuffle=False)

    model.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            recon = model(batch)
            mse   = ((recon - batch) ** 2).mean(dim=(1, 2))
            errors.extend(mse.cpu().numpy())
    errors = np.array(errors)

    # Window label = 1 if majority of frames in the window are attacks
    window_labels = []
    for idx in range(len(dataset)):
        start = dataset.indices[idx]
        end   = start + config.WINDOW_SIZE
        window_labels.append(int(frame_labels[start:end].mean() >= 0.5))

    return errors, np.array(window_labels)


# ── 3. Error distribution (all attack types) ──────────────────────────────────
def plot_error_distributions(results):
    """results: dict of {attack_name: (errors, labels, threshold)}"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), facecolor=DARK_BG)
    axes = axes.flatten()

    for ax, (name, (errors, labels, threshold)) in zip(axes, results.items()):
        color = ATTACK_COLORS[name]
        normal_e  = errors[labels == 0]
        attack_e  = errors[labels == 1]
        bins = np.linspace(0, np.percentile(errors, 99), 80)

        ax.hist(normal_e, bins=bins, color=GREEN, alpha=0.6, label="Normal")
        ax.hist(attack_e, bins=bins, color=color,  alpha=0.6, label="Attack")
        ax.axvline(threshold, color="white", linestyle="--", linewidth=1.5,
                   label=f"Threshold {threshold:.3f}")
        _style_ax(ax, f"{name} Attack — Error Distribution", "MSE", "Windows")
        ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=8)

    fig.tight_layout(pad=2)
    _save(fig, "02_error_distributions.png")


# ── 4. ROC curves ─────────────────────────────────────────────────────────────
def plot_roc_curves(results):
    fig, ax = plt.subplots(figsize=(8, 7), facecolor=DARK_BG)
    _style_ax(ax, "ROC Curves by Attack Type", "False Positive Rate", "True Positive Rate")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Random (AUC=0.50)")

    for name, (errors, labels, _) in results.items():
        if labels.sum() == 0: continue
        fpr, tpr, _ = roc_curve(labels, errors)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=ATTACK_COLORS[name], linewidth=2.5,
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    fig.tight_layout()
    _save(fig, "03_roc_curves.png")


# ── 5. Precision-Recall curves ────────────────────────────────────────────────
def plot_pr_curves(results):
    fig, ax = plt.subplots(figsize=(8, 7), facecolor=DARK_BG)
    _style_ax(ax, "Precision-Recall Curves by Attack Type", "Recall", "Precision")

    for name, (errors, labels, _) in results.items():
        if labels.sum() == 0: continue
        prec, rec, _ = precision_recall_curve(labels, errors)
        ap = average_precision_score(labels, errors)
        ax.plot(rec, prec, color=ATTACK_COLORS[name], linewidth=2.5,
                label=f"{name}  (AP = {ap:.3f})")

    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    fig.tight_layout()
    _save(fig, "04_pr_curves.png")


# ── 6. Confusion matrices ─────────────────────────────────────────────────────
def plot_confusion_matrices(results, threshold):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor=DARK_BG)
    axes = axes.flatten()

    for ax, (name, (errors, labels, thr)) in zip(axes, results.items()):
        preds = (errors > thr).astype(int)
        cm    = confusion_matrix(labels, preds)

        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_facecolor(PANEL_BG)
        ax.set_title(f"{name} Confusion Matrix",
                     color=TEXT_COL, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Attack"], color=MUTED, fontsize=9)
        ax.set_yticklabels(["Normal", "Attack"], color=MUTED, fontsize=9)
        ax.set_xlabel("Predicted", color=MUTED)
        ax.set_ylabel("Actual",    color=MUTED)
        ax.spines[:].set_color(GRID_COL)

        total = cm.sum()
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, f"{val:,}\n({100*val/total:.1f}%)",
                        ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else TEXT_COL,
                        fontsize=10, fontweight="bold")

    fig.tight_layout(pad=2)
    _save(fig, "05_confusion_matrices.png")


# ── 7. Metrics summary bar chart ──────────────────────────────────────────────
def plot_metrics_summary(results):
    names      = list(results.keys())
    accuracies, precisions, recalls, f1s, aucs = [], [], [], [], []

    for name, (errors, labels, thr) in results.items():
        preds = (errors > thr).astype(int)
        accuracies.append(accuracy_score(labels, preds))
        precisions.append(precision_score(labels, preds, zero_division=0))
        recalls.append(recall_score(labels, preds, zero_division=0))
        f1s.append(f1_score(labels, preds, zero_division=0))
        if labels.sum() > 0:
            fpr, tpr, _ = roc_curve(labels, errors)
            aucs.append(auc(fpr, tpr))
        else:
            aucs.append(0)

    x    = np.arange(len(names))
    w    = 0.15
    metrics = [
        ("Accuracy",  accuracies, BLUE),
        ("Precision", precisions, GREEN),
        ("Recall",    recalls,    AMBER),
        ("F1 Score",  f1s,        PURPLE),
        ("ROC AUC",   aucs,       TEAL),
    ]

    fig, ax = plt.subplots(figsize=(13, 6), facecolor=DARK_BG)
    _style_ax(ax, "Model Performance by Attack Type", "Attack Type", "Score")

    for i, (label, vals, color) in enumerate(metrics):
        bars = ax.bar(x + i * w, vals, w, label=label, color=color, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.2f}",
                    ha="center", va="bottom",
                    color=color, fontsize=7.5, fontweight="bold")

    ax.set_xticks(x + w * 2)
    ax.set_xticklabels(names, color=TEXT_COL, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL,
              fontsize=9, ncol=5, loc="upper right")

    # Print table to stdout
    print(f"\n{'Attack':<10} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC':>8}")
    print("─" * 55)
    for name, acc, prec, rec, f1, roc_auc in zip(names, accuracies, precisions, recalls, f1s, aucs):
        print(f"{name:<10} {acc:>9.4f} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f} {roc_auc:>8.4f}")

    fig.tight_layout()
    _save(fig, "06_metrics_summary.png")


# ── 8. Reconstruction error timeline (one per attack) ─────────────────────────
def plot_timelines(results):
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), facecolor=DARK_BG, sharex=False)

    for ax, (name, (errors, labels, thr)) in zip(axes, results.items()):
        color = ATTACK_COLORS[name]
        x     = np.arange(len(errors))

        ax.plot(x, errors, color=BLUE, linewidth=0.6, alpha=0.9)
        ax.axhline(thr, color=RED, linestyle="--", linewidth=1.2,
                   label=f"Threshold {thr:.4f}")

        # Shade attack windows
        in_attack, start = False, 0
        for i, flag in enumerate(labels):
            if flag and not in_attack:
                start = i; in_attack = True
            elif not flag and in_attack:
                ax.axvspan(start, i, color=color, alpha=0.18)
                in_attack = False
        if in_attack:
            ax.axvspan(start, len(labels), color=color, alpha=0.18)

        _style_ax(ax, f"{name} Attack — Reconstruction Error Over Time",
                  "Window index", "MSE")
        ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COL,
                  labelcolor=TEXT_COL, fontsize=8, loc="upper right")

    fig.tight_layout(pad=2)
    _save(fig, "07_attack_timelines.png")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("Loading model …")
    with open(config.ARTIFACTS_DIR / "scaler.pkl", "rb") as f:
        artifact = pickle.load(f)
    n_features = len(artifact["columns"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LSTMAutoencoder(input_size=n_features).to(device)
    model.load_state_dict(
        torch.load(config.MODEL_DIR / "lstm_autoencoder.pt", map_location=device)
    )
    model.eval()
    print(f"Model loaded  ({n_features} features, device={device})")

    threshold = json.loads((config.ARTIFACTS_DIR / "threshold.json").read_text())["threshold"]
    print(f"Threshold: {threshold:.6f}\n")

    # Run on each attack dataset
    results = {}
    for name, filename in DATASET_MAP.items():
        csv_path = config.DATASET_DIR / filename
        if not csv_path.exists():
            print(f"  Skipping {name} — {filename} not found")
            continue
        print(f"Evaluating {name} dataset …")
        errors, labels = _get_window_errors_and_labels(csv_path, model, device)
        results[name]  = (errors, labels, threshold)
        print(f"  Windows: {len(errors):,}  |  Attack windows: {labels.sum():,}  ({labels.mean()*100:.1f}%)")

    if not results:
        print("No datasets found — place KAIST CSVs in dataset/")
        return

    print("\nGenerating plots …")
    plot_loss_curves()
    plot_error_distributions(results)
    plot_roc_curves(results)
    plot_pr_curves(results)
    plot_confusion_matrices(results, threshold)
    plot_metrics_summary(results)
    plot_timelines(results)

    print(f"\nAll plots saved to {config.ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
