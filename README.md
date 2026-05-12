# ECU Anomaly Detector

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react)
![ONNX](https://img.shields.io/badge/ONNX-1.15%2B-grey?logo=onnx)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)

A real-time engine anomaly detection system that trains an **LSTM Autoencoder** on normal OBD-II sensor data and flags deviations as potential faults — no labelled anomalies required for training.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  OBD-II Sensor Stream                                           │
│  rpm │ map_kpa │ maf_gs │ throttle_pct │ coolant_temp_c │ …    │
└────────────────────────┬────────────────────────────────────────┘
                         │ sliding window (50 timesteps)
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  LSTM Autoencoder  (PyTorch → ONNX)                             │
│                                                                 │
│  Input (50×7) ──► Encoder LSTM ──► Latent (32) ──►             │
│                   Decoder LSTM ──► Reconstructed (50×7)         │
│                                                                 │
│  Anomaly score = MSE(input, reconstruction)                     │
│  Threshold = 95th percentile of training errors                 │
└────────────────────────┬────────────────────────────────────────┘
                         │ ONNX Runtime
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  FastAPI  :8000                                                 │
│  POST /predict  │  GET /health  │  GET /threshold  │  GET /metrics│
└────────────────────────┬────────────────────────────────────────┘
                         │ HTTP / JSON
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  React Dashboard  :5173                                         │
│  GaugeChart │ AnomalyTimeline │ SensorPanel (7 sensors)         │
└─────────────────────────────────────────────────────────────────┘
```

---

## Quick Start (Docker Compose)

> Requires a trained model — run the Python setup steps first, then:

```bash
docker compose up --build
```

Dashboard: http://localhost:5173 · API docs: http://localhost:8000/docs

---

## Manual Setup

### 1. Python environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download a dataset

Place a CSV in `data/raw/`. Recommended sources (see Dataset section below):

- [OBD-II Vehicle Sensor Data](https://www.kaggle.com/datasets/nikitricky/random-car-obd2-data) — for training
- [OBDII Fault Dataset](https://www.kaggle.com/datasets/cephasax/obdii-ds3) — for evaluation

### 3. Train

```bash
python -m src.train
```

Trains for 50 epochs and saves `models/lstm_autoencoder.pt`.

### 4. Evaluate & calibrate threshold

```bash
python -m src.evaluate
```

Saves `artifacts/threshold.json`, `artifacts/error_distribution.png`, `artifacts/anomaly_timeline.png`.

### 5. Export to ONNX

```bash
python -m src.export
```

Saves `models/lstm_autoencoder.onnx` and prints `✓ ONNX export successful`.

### 6. Start the API

```bash
uvicorn api.main:app --reload
```

### 7. Start the dashboard

```bash
cd dashboard
npm install
npm run dev
```

Open http://localhost:5173.

---

## API Endpoints

| Method | Path         | Description                                  |
|--------|--------------|----------------------------------------------|
| GET    | `/health`    | Model status and liveness check              |
| POST   | `/predict`   | Submit a sensor window, get anomaly response |
| GET    | `/threshold` | Current calibrated threshold value           |
| GET    | `/metrics`   | Total predictions, anomaly count, rate       |

### Example `/predict` request

```json
{
  "readings": [
    {"rpm": 1500.0, "map_kpa": 60.0, "maf_gs": 8.1, "throttle_pct": 20.0,
     "coolant_temp_c": 88.0, "o2_voltage_v": 0.45, "engine_load_pct": 30.0}
  ],
  "timestamp": "2024-06-01T12:00:00Z"
}
```

*(Repeat the reading dict 50 times to fill `WINDOW_SIZE`.)*

---

## How the LSTM Autoencoder Works

The model is trained exclusively on **normal** engine data: the encoder LSTM compresses each 50-timestep window into a 32-dimensional latent vector, and the decoder LSTM reconstructs the original sequence from it. During inference, a healthy signal reconstructs accurately (low MSE), while anomalous patterns the model has never seen yield high reconstruction error. Windows whose MSE exceeds the 95th-percentile training threshold are flagged as anomalies.

---

## Dataset

| Dataset | Source | Use |
|---------|--------|-----|
| OBD-II Vehicle Sensor Data | [Kaggle](https://www.kaggle.com/datasets/nikitricky/random-car-obd2-data) | Training (normal data) |
| OBDII Fault Dataset (DS3) | [Kaggle](https://www.kaggle.com/datasets/cephasax/obdii-ds3) | Threshold calibration & evaluation |
| Car Hacking Dataset (KAIST) | [Kaggle](https://www.kaggle.com/datasets/vbrawlowicz/car-hacking-dataset) | Labelled attack evaluation |

Column names are automatically normalised via `COLUMN_ALIASES` in `src/dataset.py`.

---

## Results

After training, plots are saved to `artifacts/`:

| Artifact | Description |
|----------|-------------|
| `artifacts/error_distribution.png` | Histogram of reconstruction errors with threshold line |
| `artifacts/anomaly_timeline.png` | Per-window MSE over time with anomaly regions shaded |
| `artifacts/train_loss.json` | Epoch-by-epoch training loss |
| `artifacts/val_loss.json` | Epoch-by-epoch validation loss |

*(Run training and evaluation to populate these.)*

---

## Tech Stack

- **Model**: PyTorch LSTM Autoencoder → ONNX Runtime
- **API**: FastAPI + Uvicorn + Pydantic v2
- **Dashboard**: React 18 + Vite + Recharts
- **Data**: pandas + scikit-learn (MinMaxScaler)
- **Deployment**: Docker Compose
