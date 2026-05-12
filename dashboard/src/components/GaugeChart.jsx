import React from "react";
import {
  RadialBarChart,
  RadialBar,
  PolarAngleAxis,
  ResponsiveContainer,
} from "recharts";

const NORMAL_COLOR = "#22c55e";
const AMBER_COLOR = "#f59e0b";
const RED_COLOR = "#ef4444";

function scoreColor(confidence) {
  if (confidence < 0.7) return NORMAL_COLOR;
  if (confidence < 1.0) return AMBER_COLOR;
  return RED_COLOR;
}

/**
 * Radial gauge showing anomaly score vs threshold.
 *
 * Props:
 *   score      — raw MSE reconstruction error
 *   threshold  — calibrated threshold
 *   isAnomaly  — boolean
 */
export default function GaugeChart({ score = 0, threshold = 1, isAnomaly = false }) {
  const confidence = threshold > 0 ? Math.min(score / threshold, 1) : 0;
  const pct = Math.round(confidence * 100);
  const color = scoreColor(confidence);

  const data = [{ name: "score", value: pct, fill: color }];

  return (
    <div style={styles.wrapper}>
      <h3 style={styles.title}>Anomaly Score</h3>
      <div style={styles.chartWrap}>
        <ResponsiveContainer width="100%" height={200}>
          <RadialBarChart
            innerRadius="70%"
            outerRadius="100%"
            data={data}
            startAngle={180}
            endAngle={0}
          >
            <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
            <RadialBar dataKey="value" cornerRadius={6} background={{ fill: "#1e293b" }} />
          </RadialBarChart>
        </ResponsiveContainer>

        {/* Centre label */}
        <div style={{ ...styles.centreLabel, color }}>
          <span style={styles.pctText}>{pct}%</span>
          <span style={styles.statusText}>{isAnomaly ? "ANOMALY" : "NORMAL"}</span>
        </div>
      </div>

      <div style={styles.row}>
        <Stat label="Score" value={score.toFixed(5)} />
        <Stat label="Threshold" value={threshold.toFixed(5)} />
      </div>
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div style={styles.stat}>
      <span style={styles.statLabel}>{label}</span>
      <span style={styles.statValue}>{value}</span>
    </div>
  );
}

const styles = {
  wrapper: {
    background: "#1e293b",
    borderRadius: 12,
    padding: "1.25rem",
    display: "flex",
    flexDirection: "column",
    gap: 8,
  },
  title: { fontSize: 14, fontWeight: 600, color: "#94a3b8", textTransform: "uppercase", letterSpacing: 1 },
  chartWrap: { position: "relative" },
  centreLabel: {
    position: "absolute",
    top: "50%",
    left: "50%",
    transform: "translate(-50%, -20%)",
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    pointerEvents: "none",
  },
  pctText: { fontSize: 32, fontWeight: 700, lineHeight: 1 },
  statusText: { fontSize: 11, fontWeight: 600, letterSpacing: 1.5, marginTop: 4 },
  row: { display: "flex", gap: 12 },
  stat: { flex: 1, background: "#0f1117", borderRadius: 8, padding: "8px 12px" },
  statLabel: { display: "block", fontSize: 11, color: "#64748b", marginBottom: 2 },
  statValue: { display: "block", fontSize: 13, fontWeight: 600, fontFamily: "monospace" },
};
