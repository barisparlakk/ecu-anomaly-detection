import React, { useMemo } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ReferenceArea,
  ResponsiveContainer,
} from "recharts";

/**
 * Line chart of reconstruction errors over time.
 *
 * Props:
 *   history   — array of { t: number, score: number, isAnomaly: boolean }
 *   threshold — float
 */
export default function AnomalyTimeline({ history = [], threshold = 0 }) {
  // Build red reference areas for consecutive anomaly windows
  const anomalyRanges = useMemo(() => {
    const ranges = [];
    let start = null;
    history.forEach((pt, i) => {
      if (pt.isAnomaly && start === null) start = pt.t;
      if (!pt.isAnomaly && start !== null) {
        ranges.push({ x1: start, x2: history[i - 1].t });
        start = null;
      }
    });
    if (start !== null && history.length > 0) {
      ranges.push({ x1: start, x2: history[history.length - 1].t });
    }
    return ranges;
  }, [history]);

  const yMax = Math.max(threshold * 1.5, ...history.map((p) => p.score), 0.001);

  return (
    <div style={styles.wrapper}>
      <h3 style={styles.title}>Anomaly Timeline</h3>
      <ResponsiveContainer width="100%" height={200}>
        <LineChart data={history} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
          <XAxis dataKey="t" hide />
          <YAxis domain={[0, yMax]} tick={{ fontSize: 10, fill: "#64748b" }} width={48} />
          <Tooltip
            contentStyle={{ background: "#1e293b", border: "none", borderRadius: 8, fontSize: 12 }}
            labelFormatter={() => ""}
            formatter={(v) => [v.toFixed(6), "MSE"]}
          />

          {/* Anomaly shaded regions */}
          {anomalyRanges.map((r, i) => (
            <ReferenceArea key={i} x1={r.x1} x2={r.x2} fill="#ef4444" fillOpacity={0.15} />
          ))}

          {/* Threshold line */}
          <ReferenceLine
            y={threshold}
            stroke="#ef4444"
            strokeDasharray="6 3"
            label={{ value: "threshold", fill: "#ef4444", fontSize: 10, position: "insideTopRight" }}
          />

          <Line
            type="monotone"
            dataKey="score"
            stroke="#38bdf8"
            dot={false}
            strokeWidth={1.5}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

const styles = {
  wrapper: {
    background: "#1e293b",
    borderRadius: 12,
    padding: "1.25rem",
  },
  title: { fontSize: 14, fontWeight: 600, color: "#94a3b8", textTransform: "uppercase", letterSpacing: 1, marginBottom: 12 },
};
