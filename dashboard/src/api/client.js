const BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

/**
 * POST /predict with a SensorWindow payload.
 * @param {Array<Object>} readings  — array of WINDOW_SIZE sensor dicts
 * @param {string} timestamp        — ISO timestamp
 * @returns {Promise<Object>}       — AnomalyResponse
 */
export async function predict(readings, timestamp) {
  const res = await fetch(`${BASE_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ readings, timestamp }),
  });
  if (!res.ok) throw new Error(`/predict failed: ${res.status}`);
  return res.json();
}

/**
 * GET /health
 */
export async function health() {
  const res = await fetch(`${BASE_URL}/health`);
  if (!res.ok) throw new Error(`/health failed: ${res.status}`);
  return res.json();
}

/**
 * GET /threshold
 */
export async function getThreshold() {
  const res = await fetch(`${BASE_URL}/threshold`);
  if (!res.ok) throw new Error(`/threshold failed: ${res.status}`);
  return res.json();
}

/**
 * GET /metrics
 */
export async function getMetrics() {
  const res = await fetch(`${BASE_URL}/metrics`);
  if (!res.ok) throw new Error(`/metrics failed: ${res.status}`);
  return res.json();
}
