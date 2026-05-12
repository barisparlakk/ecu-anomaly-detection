"""Training loop for the LSTM Autoencoder."""

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.config import config
from src.dataset import SensorDataset, load_and_preprocess
from src.model import LSTMAutoencoder


def train(csv_path: str | Path = None) -> None:
    """Train the autoencoder on normal sensor data.

    Args:
        csv_path: Path to the dataset CSV. Defaults to the first CSV found in data/raw/.
    """
    # Resolve dataset path — check data/raw/ and dataset/ (KAIST)
    if csv_path is None:
        candidates = (
            list((config.DATA_DIR / "raw").glob("*.csv")) +
            list(config.DATASET_DIR.glob("*.csv"))
        )
        if not candidates:
            raise FileNotFoundError(
                "No CSV found in data/raw/ or dataset/. "
                "Download a dataset from Kaggle and place it there."
            )
        # Prefer files with 'normal' in the name for training; otherwise take first
        normal_files = [p for p in candidates if "normal" in p.stem.lower()]
        csv_path = normal_files[0] if normal_files else candidates[0]
        print(f"Auto-selected dataset: {csv_path}")

    scaled_data, _ = load_and_preprocess(csv_path)
    n_features = scaled_data.shape[1]

    dataset = SensorDataset(scaled_data)
    print(f"Total windows: {len(dataset)}")

    # 80/20 split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    model = LSTMAutoencoder(input_size=n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []

    for epoch in range(1, config.EPOCHS + 1):
        # --- Training ---
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(batch)
        epoch_train_loss = running_loss / train_size

        # --- Validation ---
        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch)
                running_val += criterion(output, batch).item() * len(batch)
        epoch_val_loss = running_val / val_size

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        print(
            f"Epoch {epoch:3d}/{config.EPOCHS}  "
            f"train_loss={epoch_train_loss:.6f}  val_loss={epoch_val_loss:.6f}"
        )

    # Save model
    model_path = config.MODEL_DIR / "lstm_autoencoder.pt"
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")

    # Save loss curves
    (config.ARTIFACTS_DIR / "train_loss.json").write_text(json.dumps(train_losses))
    (config.ARTIFACTS_DIR / "val_loss.json").write_text(json.dumps(val_losses))
    print("Loss curves saved to artifacts/")


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    train(csv_arg)
