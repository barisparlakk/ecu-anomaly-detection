import React, { useCallback, useEffect, useRef, useState } from "react";
import { predict, health } from "./api/client";
import GaugeChart from "./components/GaugeChart";
import AnomalyTimeline from "./components/AnomalyTimeline";
import SensorPanel from "./components/SensorPanel";

// ─── Sensor simulation ────────────────────────────────────────────────────────

// Visual OBD-II panel — display only, not sent to model
const SENSOR_DEFAULTS = {
  rpm:             { base: 1500, noise: 120, min: 600,  max: 4000 },
  map_kpa:         { base: 60,   noise: 5,   min: 20,   max: 105  },
  maf_gs:          { base: 8,    noise: 1,   min: 2,    max: 25   },
  throttle_pct:    { base: 20,   noise: 3,   min: 0,    max: 85   },
  coolant_temp_c:  { base: 88,   noise: 1,   min: 70,   max: 105  },
  o2_voltage_v:    { base: 0.45, noise: 0.05,min: 0.1,  max: 0.9  },
  engine_load_pct: { base: 30,   noise: 4,   min: 10,   max: 80   },
};

// CAN bus byte simulator — these match the model's training features (byte0..byte7)
// Normal ranges approximate the DoS_dataset normal frame byte distributions.
const CAN_BYTE_DEFAULTS = [
  { base: 5,   noise: 3  },  // byte0
  { base: 33,  noise: 10 },  // byte1
  { base: 104, noise: 20 },  // byte2
  { base: 9,   noise: 4  },  // byte3
  { base: 33,  noise: 10 },  // byte4
  { base: 33,  noise: 10 },  // byte5
  { base: 0,   noise: 2  },  // byte6
  { base: 111, noise: 15 },  // byte7
];

const WINDOW_SIZE = 50;

function makeSimulator() {
  // Visual sensor state (OBD-II display only)
  const sensorState = {};
  for (const [k, cfg] of Object.entries(SENSOR_DEFAULTS)) sensorState[k] = cfg.base;

  // CAN byte state (fed to the model)
  const byteState = CAN_BYTE_DEFAULTS.map((b) => b.base);

  let injectAnomaly = false;
  let anomalyTicks = 0;

  function forceAnomaly() {
    injectAnomaly = true;
    anomalyTicks = 30;
  }

  function tick() {
    // ~2% chance per tick of triggering an anomaly burst (25-35 ticks ≈ 50-70s)
    // Burst must be long enough (>25 ticks) to dominate the 50-tick window MSE
    if (!injectAnomaly && Math.random() < 0.02) {
      injectAnomaly = true;
      anomalyTicks = Math.floor(Math.random() * 10) + 25;
    }

    // Update visual OBD-II sensors (display only) — with mean reversion to prevent drift
    const sensorReading = {};
    for (const [k, cfg] of Object.entries(SENSOR_DEFAULTS)) {
      const reversion = (cfg.base - sensorState[k]) * 0.05;
      let delta = (Math.random() - 0.5) * 2 * cfg.noise + reversion;
      if (injectAnomaly) delta += cfg.noise * 5 * (Math.random() > 0.5 ? 1 : -1);
      sensorState[k] = Math.max(cfg.min, Math.min(cfg.max, sensorState[k] + delta));
      sensorReading[k] = sensorState[k];
    }

    // Update CAN bus bytes (sent to model)
    const canReading = {};
    CAN_BYTE_DEFAULTS.forEach((cfg, i) => {
      let delta = (Math.random() - 0.5) * 2 * cfg.noise;
      if (injectAnomaly) {
        // Flood-style anomaly: clamp bytes to extreme values like a DoS/RPM spoof attack
        delta += (Math.random() > 0.5 ? 200 : -200);
      }
      byteState[i] = Math.max(0, Math.min(255, byteState[i] + delta));
      canReading[`byte${i}`] = byteState[i];
    });

    if (injectAnomaly) {
      anomalyTicks--;
      if (anomalyTicks <= 0) injectAnomaly = false;
    }

    return { sensorReading, canReading };
  }

  tick.forceAnomaly = forceAnomaly;
  return tick;
}

// ─── App ─────────────────────────────────────────────────────────────────────

const HISTORY_MAX = 120;

export default function App() {
  const [modelStatus, setModelStatus] = useState("checking");
  const [latest, setLatest] = useState(null);          // AnomalyResponse
  const [timeline, setTimeline] = useState([]);         // [{t, score, isAnomaly}]
  const [sensors, setSensors] = useState({});           // current sensor values
  const [sensorHistory, setSensorHistory] = useState({});
  const [error, setError] = useState(null);

  const windowBuf = useRef([]);   // rolling buffer of WINDOW_SIZE readings
  const tickRef   = useRef(0);
  const simRef    = useRef(makeSimulator());

  // Check model health on mount
  useEffect(() => {
    health()
      .then((h) => setModelStatus(h.model_loaded?.toLowerCase() === "true" ? "ready" : "no-model"))
      .catch(() => setModelStatus("offline"));
  }, []);

  const tick = useCallback(async () => {
    const { sensorReading, canReading } = simRef.current();
    tickRef.current += 1;

    // Rolling window of CAN byte readings — these go to the model
    windowBuf.current = [...windowBuf.current.slice(-(WINDOW_SIZE - 1)), canReading];
    const buf = windowBuf.current;

    // Update visual OBD-II sensor display
    setSensors({ ...sensorReading });
    setSensorHistory((prev) => {
      const next = { ...prev };
      for (const k of Object.keys(sensorReading)) {
        next[k] = [...(prev[k] || []).slice(-49), sensorReading[k]];
      }
      return next;
    });

    // Only POST when we have a full window and the model is available
    if (buf.length < WINDOW_SIZE || modelStatus !== "ready") return;

    try {
      const result = await predict(buf, new Date().toISOString());
      setLatest(result);
      setTimeline((prev) => [
        ...prev.slice(-(HISTORY_MAX - 1)),
        { t: tickRef.current, score: result.score, isAnomaly: result.is_anomaly },
      ]);
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }, [modelStatus]);

  // Poll every 2 seconds
  useEffect(() => {
    const id = setInterval(tick, 2000);
    return () => clearInterval(id);
  }, [tick]);

  const statusInfo = {
    ready:    { label: "Model ready",    color: "#22c55e" },
    "no-model":{ label: "No model — simulating only", color: "#f59e0b" },
    offline:  { label: "API offline",    color: "#ef4444" },
    checking: { label: "Connecting…",   color: "#64748b" },
  }[modelStatus] || { label: modelStatus, color: "#64748b" };

  return (
    <div style={styles.app}>
      {/* Header */}
      <header style={styles.header}>
        <div style={styles.headerLeft}>
          <span style={styles.logo}>⚙</span>
          <h1 style={styles.heading}>ECU Anomaly Detector</h1>
        </div>
        <div style={styles.headerRight}>
          <button
            style={styles.triggerBtn}
            onClick={() => simRef.current.forceAnomaly()}
          >
            Inject Attack
          </button>
          <div style={{ ...styles.badge, background: statusInfo.color + "22", color: statusInfo.color, border: `1px solid ${statusInfo.color}44` }}>
            <span style={{ ...styles.badgeDot, background: statusInfo.color }} />
            {statusInfo.label}
          </div>
        </div>
      </header>

      {error && <div style={styles.errorBar}>API error: {error}</div>}

      {/* Main grid */}
      <main style={styles.main}>
        {/* Gauge */}
        <div style={styles.gaugeCol}>
          <GaugeChart
            score={latest?.score ?? 0}
            threshold={latest?.threshold ?? 1}
            isAnomaly={latest?.is_anomaly ?? false}
          />
        </div>

        {/* Timeline */}
        <div style={styles.timelineCol}>
          <AnomalyTimeline
            history={timeline}
            threshold={latest?.threshold ?? 0}
          />
        </div>

        {/* Sensors — full width */}
        <div style={styles.sensorRow}>
          <SensorPanel sensors={sensors} history={sensorHistory} />
        </div>
      </main>
    </div>
  );
}

const styles = {
  app: { display: "flex", flexDirection: "column", minHeight: "100vh", padding: "0 0 2rem" },
  header: {
    display: "flex", alignItems: "center", justifyContent: "space-between",
    padding: "1rem 1.5rem",
    background: "#1e293b",
    borderBottom: "1px solid #334155",
    marginBottom: "1.25rem",
  },
  headerLeft: { display: "flex", alignItems: "center", gap: 10 },
  logo: { fontSize: 22 },
  heading: { fontSize: 18, fontWeight: 700, color: "#f1f5f9" },
  headerRight: { display: "flex", alignItems: "center", gap: 10 },
  triggerBtn: {
    background: "#7f1d1d",
    color: "#fca5a5",
    border: "1px solid #ef444444",
    borderRadius: 20,
    padding: "4px 14px",
    fontSize: 12,
    fontWeight: 600,
    cursor: "pointer",
  },
  badge: {
    display: "flex", alignItems: "center", gap: 6,
    borderRadius: 20, padding: "4px 12px", fontSize: 12, fontWeight: 600,
  },
  badgeDot: { width: 7, height: 7, borderRadius: "50%" },
  errorBar: {
    margin: "0 1.5rem 1rem",
    padding: "8px 14px",
    background: "#7f1d1d",
    color: "#fca5a5",
    borderRadius: 8,
    fontSize: 13,
  },
  main: {
    display: "grid",
    gridTemplateColumns: "260px 1fr",
    gridTemplateRows: "auto auto",
    gap: "1.25rem",
    padding: "0 1.5rem",
  },
  gaugeCol: { gridColumn: "1", gridRow: "1" },
  timelineCol: { gridColumn: "2", gridRow: "1" },
  sensorRow: { gridColumn: "1 / -1", gridRow: "2" },
};
