"""ONNX Runtime inference wrapper for the ECU anomaly detector."""

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort

from api.schemas import AnomalyResponse, SensorWindow
from src.config import config


class OnnxInferenceEngine:
    """Loads the ONNX model, scaler, and threshold; runs predictions."""

    def __init__(self):
        onnx_path = config.MODEL_DIR / "lstm_autoencoder.onnx"
        scaler_path = config.ARTIFACTS_DIR / "scaler.pkl"
        threshold_path = config.ARTIFACTS_DIR / "threshold.json"

        if not onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {onnx_path}. "
                "Run `python -m src.train` then `python -m src.export` first."
            )

        self.session = ort.InferenceSession(str(onnx_path))
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        with open(scaler_path, "rb") as f:
            artifact = pickle.load(f)
        self.scaler = artifact["scaler"]
        self.columns: List[str] = artifact["columns"]

        threshold_data = json.loads(threshold_path.read_text())
        self.threshold: float = threshold_data["threshold"]

        print(
            f"Inference engine ready — "
            f"{len(self.columns)} sensors, threshold={self.threshold:.6f}"
        )

    def predict(self, window: SensorWindow) -> AnomalyResponse:
        """Run the autoencoder on a single SensorWindow and return an AnomalyResponse."""
        # Build (WINDOW_SIZE, n_features) array using the columns the model was trained on
        rows = []
        for reading in window.readings:
            row = [reading.get(col, 0.0) for col in self.columns]
            rows.append(row)
        raw = np.array(rows, dtype=np.float32)  # (WINDOW_SIZE, n_features)

        # Scale using the fitted scaler
        scaled = self.scaler.transform(raw).astype(np.float32)

        # ONNX inference expects (batch, seq_len, n_features)
        inp = scaled[np.newaxis, ...]  # (1, WINDOW_SIZE, n_features)
        recon = self.session.run([self.output_name], {self.input_name: inp})[0]

        # Per-window MSE
        score = float(np.mean((recon - inp) ** 2))
        confidence = round(min(score / self.threshold, 2.0), 4)  # cap at 2× for display

        return AnomalyResponse(
            is_anomaly=score > self.threshold,
            score=round(score, 6),
            threshold=round(self.threshold, 6),
            confidence=confidence,
            sensors_used=self.columns,
            timestamp=window.timestamp,
        )
