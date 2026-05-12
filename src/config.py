"""Central configuration for the ECU Anomaly Detection system."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).parent.parent


@dataclass
class Config:
    # Sliding window parameters
    WINDOW_SIZE: int = 50
    STEP_SIZE: int = 10

    # Model architecture
    HIDDEN_SIZE: int = 64
    NUM_LAYERS: int = 2
    LATENT_DIM: int = 32

    # Training
    EPOCHS: int = 50
    BATCH_SIZE: int = 128
    LEARNING_RATE: float = 1e-3

    # Anomaly detection
    THRESHOLD_PERCENTILE: int = 95

    # Sensor columns (standard names after aliasing — used for OBD-II CSVs)
    SENSOR_COLS: List[str] = field(default_factory=lambda: [
        "rpm",
        "map_kpa",
        "maf_gs",
        "throttle_pct",
        "coolant_temp_c",
        "o2_voltage_v",
        "engine_load_pct",
    ])

    # CAN bus byte feature names (used when dataset is KAIST / headerless format)
    CAN_FEATURE_COLS: List[str] = field(default_factory=lambda: [
        "byte0", "byte1", "byte2", "byte3",
        "byte4", "byte5", "byte6", "byte7",
    ])

    # Paths
    DATA_DIR: Path = PROJECT_ROOT / "data"
    DATASET_DIR: Path = PROJECT_ROOT / "dataset"   # KAIST datasets live here
    MODEL_DIR: Path = PROJECT_ROOT / "models"
    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

    def __post_init__(self):
        self.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        (self.DATA_DIR / "raw").mkdir(parents=True, exist_ok=True)


# Singleton instance used across the project
config = Config()
