"""Dataset loading, preprocessing, and PyTorch Dataset wrapper."""

import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

from src.config import config

# Map raw column names (from various dataset sources) to standard names
COLUMN_ALIASES = {
    # KAIST CAN bus columns
    "SPEED": "vehicle_speed_kmh",
    "ENGINE_RPM": "rpm",
    "COOLANT_TEMP": "coolant_temp_c",
    "ENGINE_LOAD": "engine_load_pct",
    "THROTTLE_POS": "throttle_pct",
    "MAF": "maf_gs",
    "SHORT_FUEL_TRIM": "short_fuel_trim_pct",
    # OBD-II generic variations
    "rpm": "rpm",
    "coolant_temp": "coolant_temp_c",
    "throttle_pos": "throttle_pct",
    "maf": "maf_gs",
    "engine_load": "engine_load_pct",
    # Additional common aliases
    "RPM": "rpm",
    "MAP": "map_kpa",
    "MAF_GS": "maf_gs",
    "THROTTLE_PCT": "throttle_pct",
    "COOLANT_TEMP_C": "coolant_temp_c",
    "O2_VOLTAGE_V": "o2_voltage_v",
    "ENGINE_LOAD_PCT": "engine_load_pct",
}


class SensorDataset(Dataset):
    """Sliding-window dataset over a (N, n_features) sensor array."""

    def __init__(self, data: np.ndarray, window_size: int = None, step_size: int = None):
        """
        Args:
            data: Array of shape (N, n_features) — already scaled.
            window_size: Number of timesteps per window.
            step_size: Stride between consecutive windows.
        """
        self.window_size = window_size or config.WINDOW_SIZE
        self.step_size = step_size or config.STEP_SIZE
        self.data = torch.tensor(data, dtype=torch.float32)

        # Pre-compute start indices for each window
        max_start = len(data) - self.window_size
        self.indices = list(range(0, max_start + 1, self.step_size))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = self.indices[idx]
        return self.data[start : start + self.window_size]


def _is_can_bus_format(csv_path: Path) -> bool:
    """Return True if the CSV looks like a headerless KAIST CAN bus file."""
    sample = pd.read_csv(csv_path, header=None, nrows=20, dtype=str)
    # KAIST rows have variable length; flag ('R'/'T') is always the last non-null value.
    # Accept if ≥80% of rows have a flag-like last token.
    flag_count = 0
    for _, row in sample.iterrows():
        vals = [v.strip() for v in row if isinstance(v, str) and v.strip() and v.strip() != "nan"]
        if vals and vals[-1] in {"R", "T"}:
            flag_count += 1
    return flag_count >= len(sample) * 0.8


def _load_can_bus(csv_path: Path, normal_only: bool = True) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Parse a KAIST CAN bus CSV into a DataFrame with byte0..byte7 columns.

    Returns (df_bytes, labels) where labels is a 0/1 array (1 = attack).
    """
    print("  Detected KAIST CAN bus format — parsing with variable DLC support …")
    df = _parse_can_df(csv_path)
    print(f"  Total frames: {len(df):,}  (R={(df['flag']=='R').sum():,}  T={(df['flag']=='T').sum():,})")

    labels = (df["flag"] == "T").astype(int).values

    if normal_only:
        df = df[df["flag"] == "R"].copy()
        print(f"  Keeping normal frames only: {len(df):,}")

    byte_cols = [f"byte{i}" for i in range(8)]
    df[byte_cols] = df[byte_cols].astype(int)
    return df[byte_cols], labels


def load_and_preprocess(
    csv_path: str | Path,
    normal_only: bool = True,
) -> Tuple[np.ndarray, MinMaxScaler]:
    """
    Load a CSV (OBD-II named columns or KAIST CAN bus headerless), normalise,
    and save the scaler.  Auto-detects the format.

    Args:
        csv_path:    Path to the dataset CSV.
        normal_only: For CAN bus files — train on normal frames only (flag == 'R').

    Returns:
        scaled_array: float32 array of shape (N, n_features)
        scaler:       fitted MinMaxScaler
    """
    csv_path = Path(csv_path)
    print(f"Loading dataset from {csv_path} …")

    if _is_can_bus_format(csv_path):
        df, _ = _load_can_bus(csv_path, normal_only=normal_only)
        available = list(df.columns)  # byte0..byte7
    else:
        df_raw = pd.read_csv(csv_path)
        print(f"  Raw shape: {df_raw.shape}")

        rename_map = {col: COLUMN_ALIASES[col] for col in df_raw.columns if col in COLUMN_ALIASES}
        df_raw = df_raw.rename(columns=rename_map)

        available = [c for c in config.SENSOR_COLS if c in df_raw.columns]
        if not available:
            raise ValueError(
                f"None of the expected sensor columns found in {csv_path}.\n"
                f"File columns: {list(df_raw.columns)}\n"
                f"Expected (after aliasing): {config.SENSOR_COLS}"
            )
        missing = [c for c in config.SENSOR_COLS if c not in df_raw.columns]
        if missing:
            print(f"  Warning — columns not found, skipping: {missing}")

        df = df_raw[available].dropna()

    print(f"  After preprocessing: {df.shape}  features: {available}")

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df.values).astype(np.float32)

    scaler_path = config.ARTIFACTS_DIR / "scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump({"scaler": scaler, "columns": available}, f)
    print(f"  Scaler saved to {scaler_path}")

    return scaled, scaler


def _parse_can_df(csv_path: Path) -> pd.DataFrame:
    """
    Parse a KAIST CAN bus CSV robustly, handling variable DLC (rows with <8 data bytes).
    Reads line-by-line to avoid pandas column-count mismatches.

    Returns a DataFrame with columns: byte0..byte7 (int, 0-padded), flag (str 'R'/'T').
    """
    records = []
    with open(csv_path, "r") as fh:
        for line in fh:
            vals = [v.strip() for v in line.strip().split(",") if v.strip()]
            if len(vals) < 4:
                continue
            flag = vals[-1]
            if flag not in ("R", "T"):
                continue
            byte_vals = vals[3:-1]  # between dlc and flag
            decoded = []
            for b in byte_vals[:8]:
                try:
                    decoded.append(int(b, 16))
                except ValueError:
                    decoded.append(0)
            decoded += [0] * (8 - len(decoded))
            records.append(decoded + [flag])

    cols = [f"byte{i}" for i in range(8)] + ["flag"]
    return pd.DataFrame(records, columns=cols)


def load_with_labels(csv_path: str | Path) -> Tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Like load_and_preprocess but returns ALL frames (normal + attack) plus labels.
    Useful for evaluation.  Only works with KAIST CAN bus format.
    """
    csv_path = Path(csv_path)
    if not _is_can_bus_format(csv_path):
        raise ValueError("load_with_labels only supports KAIST CAN bus format files.")

    print(f"  Parsing {csv_path.name} (variable DLC handling) …")
    df = _parse_can_df(csv_path)
    print(f"  Total frames: {len(df):,}  (R={( df['flag']=='R').sum():,}  T={(df['flag']=='T').sum():,})")

    labels = (df["flag"] == "T").astype(int).values
    byte_cols = [f"byte{i}" for i in range(8)]
    df[byte_cols] = df[byte_cols].astype(int)

    # Fit scaler on normal frames, transform all
    normal_vals = df.loc[df["flag"] == "R", byte_cols].values
    scaler = MinMaxScaler()
    scaler.fit(normal_vals)
    scaled = scaler.transform(df[byte_cols].values).astype(np.float32)

    return scaled, labels, scaler
