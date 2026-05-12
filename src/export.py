"""Export the trained LSTM Autoencoder to ONNX format."""

import sys
from pathlib import Path

import numpy as np
import torch

from src.config import config
from src.model import LSTMAutoencoder


def export_onnx(n_features: int = None) -> None:
    """Load the trained model and export it to ONNX, then verify with onnxruntime."""
    import onnxruntime as ort

    model_pt_path = config.MODEL_DIR / "lstm_autoencoder.pt"
    onnx_path = config.MODEL_DIR / "lstm_autoencoder.onnx"

    if n_features is None:
        # Try to infer from the saved scaler artifact
        import pickle
        scaler_path = config.ARTIFACTS_DIR / "scaler.pkl"
        if scaler_path.exists():
            with open(scaler_path, "rb") as f:
                data = pickle.load(f)
            n_features = len(data["columns"])
            print(f"Inferred n_features={n_features} from scaler artifact")
        else:
            n_features = len(config.SENSOR_COLS)
            print(f"Falling back to n_features={n_features} (all SENSOR_COLS)")

    device = torch.device("cpu")
    model = LSTMAutoencoder(input_size=n_features).to(device)
    model.load_state_dict(torch.load(model_pt_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_pt_path}")

    dummy = torch.randn(1, config.WINDOW_SIZE, n_features)

    # PyTorch 2.5+ defaults to the dynamo exporter (needs onnxscript).
    # Force the stable TorchScript-based path with dynamo=False.
    export_kwargs = dict(
        input_names=["sensor_window"],
        output_names=["reconstruction"],
        dynamic_axes={
            "sensor_window": {0: "batch_size"},
            "reconstruction": {0: "batch_size"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        # Older PyTorch that doesn't have the dynamo parameter
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
    print(f"ONNX model saved to {onnx_path}")

    # Verify with onnxruntime
    session = ort.InferenceSession(str(onnx_path))
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    result = session.run([output_name], {input_name: dummy.numpy()})

    print(f"  Input  shape: {dummy.shape}")
    print(f"  Output shape: {np.array(result[0]).shape}")
    print("✓ ONNX export successful")


if __name__ == "__main__":
    n_feat = int(sys.argv[1]) if len(sys.argv) > 1 else None
    export_onnx(n_feat)
