"""FastAPI application — ECU Anomaly Detection inference service."""

from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.inference import OnnxInferenceEngine
from api.schemas import AnomalyResponse, SensorWindow

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
_engine: OnnxInferenceEngine | None = None
_stats: Dict[str, Any] = {"total": 0, "anomalies": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    try:
        _engine = OnnxInferenceEngine()
    except FileNotFoundError as exc:
        # Allow the API to start even without a trained model (returns 503 on /predict)
        print(f"WARNING: {exc}")
        _engine = None
    yield
    _engine = None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ECU Anomaly Detector",
    description="LSTM-Autoencoder-based real-time OBD-II anomaly detection",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "model": "lstm_autoencoder",
        "model_loaded": str(_engine is not None),
    }


@app.post("/predict", response_model=AnomalyResponse)
def predict(window: SensorWindow) -> AnomalyResponse:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training and export first.")
    result = _engine.predict(window)
    _stats["total"] += 1
    if result.is_anomaly:
        _stats["anomalies"] += 1
    return result


@app.get("/threshold")
def threshold() -> Dict[str, float]:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {"threshold": _engine.threshold}


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    total = _stats["total"]
    anomalies = _stats["anomalies"]
    return {
        "total_predictions": total,
        "anomaly_count": anomalies,
        "anomaly_rate": round(anomalies / total, 4) if total > 0 else 0.0,
    }
