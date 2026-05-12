import React from "react";
import { LineChart, Line, ResponsiveContainer, Tooltip } from "recharts";

// Normal operating ranges from DATASET_GUIDE.md
const SENSOR_RANGES = {
  rpm:             { label: "RPM",          unit: "rpm",  min: 600,  max: 4000 },
  map_kpa:         { label: "MAP",          unit: "kPa",  min: 20,   max: 105  },
  maf_gs:          { label: "MAF",          unit: "g/s",  min: 2,    max: 25   },
  throttle_pct:    { label: "Throttle",     unit: "%",    min: 0,    max: 85   },
  coolant_temp_c:  { label: "Coolant Temp", unit: "°C",   min: 70,   max: 105  },
  o2_voltage_v:    { label: "O2 Voltage",   unit: "V",    min: 0.1,  max: 0.9  },
  engine_load_pct: { label: "Engine Load",  unit: "%",    min: 10,   max: 80   },
};

function cardColor(value, key) {
  const range = SENSOR_RANGES[key];
  if (!range) return "#22c55e";
  if (value < range.min || value > range.max) return "#ef4444";
  const span = range.max - range.min;
  const margin = span * 0.1;
  if (value < range.min + margin || value > range.max - margin) return "#f59e0b";
  return "#22c55e";
}

/**
 * Grid of sensor cards, each with current value + sparkline.
 *
 * Props:
 *   sensors   — { [sensorKey]: number }  current values
 *   history   — { [sensorKey]: number[] } last 50 readings per sensor
 */
export default function SensorPanel({ sensors = {}, history = {} }) {
  const keys = Object.keys(SENSOR_RANGES);

  return (
    <div style={styles.wrapper}>
      <h3 style={styles.title}>Sensor Panel</h3>
      <div style={styles.grid}>
        {keys.map((key) => {
          const range = SENSOR_RANGES[key];
          const value = sensors[key] ?? 0;
          const sparkData = (history[key] || []).map((v, i) => ({ i, v }));
          const color = cardColor(value, key);

          return (
            <div key={key} style={{ ...styles.card, borderColor: color + "44" }}>
              <div style={styles.cardHeader}>
                <span style={styles.sensorName}>{range.label}</span>
                <span style={{ ...styles.dot, background: color }} />
              </div>
              <div style={{ ...styles.value, color }}>
                {value.toFixed(1)}
                <span style={styles.unit}> {range.unit}</span>
              </div>
              <div style={styles.spark}>
                <ResponsiveContainer width="100%" height={36}>
                  <LineChart data={sparkData}>
                    <Tooltip
                      contentStyle={{ background: "#0f1117", border: "none", fontSize: 10, borderRadius: 6 }}
                      formatter={(v) => [v.toFixed(2), range.label]}
                      labelFormatter={() => ""}
                    />
                    <Line
                      type="monotone"
                      dataKey="v"
                      stroke={color}
                      dot={false}
                      strokeWidth={1.5}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div style={styles.rangeRow}>
                <span style={styles.rangeText}>{range.min}</span>
                <span style={styles.rangeText}>{range.max} {range.unit}</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

const styles = {
  wrapper: {
    background: "#1e293b",
    borderRadius: 12,
    padding: "1.25rem",
  },
  title: {
    fontSize: 14, fontWeight: 600, color: "#94a3b8",
    textTransform: "uppercase", letterSpacing: 1, marginBottom: 12,
  },
  grid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
    gap: 12,
  },
  card: {
    background: "#0f1117",
    borderRadius: 10,
    padding: "12px 14px",
    border: "1px solid transparent",
    display: "flex",
    flexDirection: "column",
    gap: 4,
  },
  cardHeader: { display: "flex", justifyContent: "space-between", alignItems: "center" },
  sensorName: { fontSize: 11, color: "#64748b", fontWeight: 600, textTransform: "uppercase", letterSpacing: 0.8 },
  dot: { width: 8, height: 8, borderRadius: "50%" },
  value: { fontSize: 22, fontWeight: 700, lineHeight: 1.2 },
  unit: { fontSize: 12, fontWeight: 400, color: "#94a3b8" },
  spark: { marginTop: 4 },
  rangeRow: { display: "flex", justifyContent: "space-between", marginTop: 2 },
  rangeText: { fontSize: 9, color: "#475569" },
};
