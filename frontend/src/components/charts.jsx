import { useState } from "react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmt } from "./ui";

// Single-series charts use one blue; the heatmap is blue <-> gray <-> red (diverging)
const SERIES = "#2d6be4";
const GRID = "#e7e7e7";
const AXIS = "#c2c2c2";
const INK_2 = "#666666";
const CONTEXT = "#5b6474"; // actual history: context gray, the forecast is the one colored series

const axisProps = {
  stroke: AXIS,
  tick: { fill: INK_2, fontSize: 11 },
  tickLine: false,
};

function ChartTooltip({ active, payload, render }) {
  if (!active || !payload?.length) return null;
  return <div className="chart-tooltip">{render(payload[0].payload)}</div>;
}

export function Histogram({ bins, height = 220 }) {
  const data = bins.map((b) => ({ ...b, label: fmt(b.start) }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barCategoryGap={2}>
        <CartesianGrid vertical={false} stroke={GRID} />
        <XAxis dataKey="label" {...axisProps} interval="preserveStartEnd" minTickGap={24} />
        <YAxis {...axisProps} axisLine={false} width={48} />
        <Tooltip
          cursor={{ fill: "rgba(37,125,224,0.08)" }}
          content={
            <ChartTooltip
              render={(d) => (
                <>
                  <strong>
                    {fmt(d.start)} – {fmt(d.end)}
                  </strong>
                  <span>{d.count.toLocaleString()} rows</span>
                </>
              )}
            />
          }
        />
        <Bar dataKey="count" fill={SERIES} radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

// Horizontal bars: categories, missing %, class balance, feature relation
export function HBars({ data, labelKey, valueKey, valueSuffix = "", height, domain, render }) {
  const h = height || Math.max(120, data.length * 28 + 24);
  return (
    <ResponsiveContainer width="100%" height={h}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 48, left: 8, bottom: 4 }} barCategoryGap={4}>
        <CartesianGrid horizontal={false} stroke={GRID} />
        <XAxis type="number" {...axisProps} domain={domain} />
        <YAxis
          type="category"
          dataKey={labelKey}
          {...axisProps}
          width={130}
          tickFormatter={(v) => (String(v).length > 18 ? String(v).slice(0, 17) + "…" : v)}
        />
        <Tooltip
          cursor={{ fill: "rgba(37,125,224,0.08)" }}
          content={
            <ChartTooltip
              render={
                render ||
                ((d) => (
                  <>
                    <strong>{d[labelKey]}</strong>
                    <span>
                      {fmt(d[valueKey])}
                      {valueSuffix}
                    </span>
                  </>
                ))
              }
            />
          }
        />
        <Bar
          dataKey={valueKey}
          fill={SERIES}
          radius={4}
          label={{ position: "right", fill: INK_2, fontSize: 11, formatter: (v) => fmt(v) + valueSuffix }}
        >
          {data.map((_, i) => (
            <Cell key={i} fill={SERIES} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// Correlation bars: positive / negative (diverging pair) + sign text
export function SignedBars({ data, labelKey, valueKey }) {
  const h = Math.max(120, data.length * 28 + 24);
  return (
    <ResponsiveContainer width="100%" height={h}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 48, left: 8, bottom: 4 }} barCategoryGap={4}>
        <CartesianGrid horizontal={false} stroke={GRID} />
        <XAxis type="number" domain={[-1, 1]} {...axisProps} />
        <YAxis type="category" dataKey={labelKey} {...axisProps} width={130} />
        <Tooltip
          cursor={{ fill: "rgba(37,125,224,0.08)" }}
          content={
            <ChartTooltip
              render={(d) => (
                <>
                  <strong>{d[labelKey]}</strong>
                  <span>r = {fmt(d[valueKey], 3)}</span>
                </>
              )}
            />
          }
        />
        <Bar dataKey={valueKey} radius={4} label={{ position: "right", fill: INK_2, fontSize: 11, formatter: (v) => fmt(v, 2) }}>
          {data.map((d, i) => (
            <Cell key={i} fill={d[valueKey] >= 0 ? "#2d6be4" : "#e8333c"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function Timeline({ data, height = 220 }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={GRID} />
        <XAxis dataKey="period" {...axisProps} minTickGap={32} />
        <YAxis {...axisProps} axisLine={false} width={48} />
        <Tooltip
          cursor={{ stroke: AXIS }}
          content={
            <ChartTooltip
              render={(d) => (
                <>
                  <strong>{d.period}</strong>
                  <span>{d.count.toLocaleString()} rows</span>
                </>
              )}
            />
          }
        />
        <Line type="monotone" dataKey="count" stroke={SERIES} strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}

// Diverging scale: -1 red, 0 neutral gray, +1 blue
function corrColor(v) {
  if (v === null || v === undefined) return "#f4f4f4";
  const t = Math.min(Math.abs(v), 1);
  const mid = [239, 239, 239];
  const end = v >= 0 ? [23, 87, 172] : [196, 40, 41];
  const c = mid.map((m, i) => Math.round(m + (end[i] - m) * t));
  return `rgb(${c.join(",")})`;
}

export function CorrelationHeatmap({ columns, matrix }) {
  const [hover, setHover] = useState(null);
  const size = columns.length > 15 ? 26 : 38;

  return (
    <div className="heatmap-wrap">
      <div className="heatmap-readout">
        {hover ? (
          <>
            <strong>
              {hover.a} × {hover.b}
            </strong>{" "}
            r = {fmt(hover.v, 3)}
          </>
        ) : (
          <span className="muted">Hover a cell to see the correlation</span>
        )}
      </div>
      <div className="heatmap-scroll">
        <table className="heatmap" style={{ "--cell": `${size}px` }}>
          <thead>
            <tr>
              <th />
              {columns.map((c) => (
                <th key={c} className="hm-col" title={c}>
                  <span>{c}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={columns[i]}>
                <th className="hm-row" title={columns[i]}>
                  {columns[i]}
                </th>
                {row.map((v, j) => (
                  <td
                    key={j}
                    style={{
                      background: corrColor(v),
                      color: v !== null && Math.abs(v) > 0.55 ? "#fff" : "#191919",
                      outline: hover && hover.i === i && hover.j === j ? "2px solid #191919" : "none",
                    }}
                    onMouseEnter={() => setHover({ i, j, a: columns[i], b: columns[j], v })}
                    onMouseLeave={() => setHover(null)}
                  >
                    {size > 30 && v !== null ? v.toFixed(2) : ""}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="heatmap-legend">
        <span>−1</span>
        <span className="hm-gradient" />
        <span>+1</span>
      </div>
    </div>
  );
}

// Forecast: actual history (gray context), the model's forecast for the holdout period (dashed,
// compare with the actual line) and the future forecast with 80% / 95% bands from backtest errors.
const shortDate = (iso) => (iso || "").replace("T00:00:00", "").replace("T", " ").slice(0, 16);

export function ForecastChart({ history, holdoutStart, holdout = [], future = [], height = 320 }) {
  const rows = new Map();
  const row = (t) => rows.get(t) || rows.set(t, { t }).get(t);
  history.timestamps.forEach((t, i) => (row(t).actual = history.values[i]));
  const holdoutTimes = history.timestamps.filter((t) => t >= holdoutStart);
  holdoutTimes.forEach((t, i) => holdout[i] != null && (row(t).holdout = holdout[i]));
  future.forEach((f) => {
    const r = row(f.timestamp);
    r.forecast = f.forecast;
    r.band80 = [f.lower_80, f.upper_80];
    r.band95 = [f.lower_95, f.upper_95];
  });
  // join the future line to the last actual point so the forecast visibly continues the series
  const last = history.timestamps[history.timestamps.length - 1];
  if (future.length && last) row(last).forecast = row(last).actual;
  const data = [...rows.values()].sort((a, b) => (a.t < b.t ? -1 : 1));

  const tooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    const d = payload[0].payload;
    const line = (label, v) => v != null && <div>{label}: <strong>{fmt(v)}</strong></div>;
    return (
      <div className="chart-tooltip">
        <strong>{shortDate(d.t)}</strong>
        {line("Actual", d.actual)}
        {line("Holdout forecast", d.holdout)}
        {d.band80 && line("Forecast", d.forecast)}
        {d.band80 && <div className="muted">80%: {fmt(d.band80[0])} to {fmt(d.band80[1])}</div>}
        {d.band95 && <div className="muted">95%: {fmt(d.band95[0])} to {fmt(d.band95[1])}</div>}
      </div>
    );
  };

  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={GRID} />
        <XAxis dataKey="t" {...axisProps} tickFormatter={shortDate} minTickGap={40} />
        <YAxis {...axisProps} axisLine={false} width={56} tickFormatter={fmt} domain={["auto", "auto"]} />
        <Tooltip content={tooltip} cursor={{ stroke: AXIS, strokeDasharray: "3 3" }} />
        <Legend iconType="plainline" wrapperStyle={{ fontSize: 12, color: INK_2 }} />
        <Area dataKey="band95" name="95% interval" stroke="none" fill={SERIES} fillOpacity={0.1} isAnimationActive={false} />
        <Area dataKey="band80" name="80% interval" stroke="none" fill={SERIES} fillOpacity={0.2} isAnimationActive={false} />
        <Line dataKey="actual" name="Actual" stroke={CONTEXT} strokeWidth={2} dot={false} isAnimationActive={false} />
        {holdout.length > 0 && (
          <Line dataKey="holdout" name="Holdout forecast" stroke={SERIES} strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
        )}
        <Line dataKey="forecast" name="Forecast" stroke={SERIES} strokeWidth={2} dot={false} isAnimationActive={false} />
        {holdoutStart && holdoutTimes.length > 0 && <ReferenceLine x={holdoutTimes[0]} stroke={AXIS} strokeDasharray="3 3" label={{ value: "holdout", position: "insideTopLeft", fill: INK_2, fontSize: 11 }} />}
        {future.length > 0 && <ReferenceLine x={last} stroke={AXIS} label={{ value: "forecast", position: "insideTopRight", fill: INK_2, fontSize: 11 }} />}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

// Anomaly scores: normal rows in the series blue, rows past the cut-off in red, a labelled line at the cut-off
const FLAGGED = "#e8333c";

export function ScoreHistogram({ histogram, threshold, height = 220 }) {
  const { counts, edges } = histogram;
  const data = counts.map((count, i) => ({
    count,
    start: edges[i],
    end: edges[i + 1],
    mid: (edges[i] + edges[i + 1]) / 2,
    flagged: threshold != null && edges[i] >= threshold,
  }));
  const cut = data.findIndex((d) => d.flagged);
  return (
    <>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} margin={{ top: 16, right: 8, left: 0, bottom: 0 }} barCategoryGap={2}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="mid" {...axisProps} tickFormatter={(v) => fmt(v)} interval="preserveStartEnd" minTickGap={28} />
          <YAxis {...axisProps} axisLine={false} width={48} scale="sqrt" />
          <Tooltip
            cursor={{ fill: "rgba(37,125,224,0.08)" }}
            content={
              <ChartTooltip
                render={(d) => (
                  <>
                    <strong>
                      Score {fmt(d.start)} – {fmt(d.end)}
                    </strong>
                    <span>
                      {d.count.toLocaleString()} rows{d.flagged ? " · flagged" : ""}
                    </span>
                  </>
                )}
              />
            }
          />
          <Bar dataKey="count" radius={[4, 4, 0, 0]}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.flagged ? FLAGGED : SERIES} />
            ))}
          </Bar>
          {cut > 0 && (
            <ReferenceLine x={data[cut].mid} stroke={INK_2} strokeDasharray="4 3" label={{ value: "cut-off", position: "top", fill: INK_2, fontSize: 11 }} />
          )}
        </BarChart>
      </ResponsiveContainer>
      <div className="chart-legend">
        <span><i style={{ background: SERIES }} /> Normal rows</span>
        <span><i style={{ background: FLAGGED }} /> Flagged as unusual</span>
        <span className="muted">Higher score = more unusual · bar heights on a square-root scale so small bars stay visible</span>
      </div>
    </>
  );
}

// Phase 9 drift: the training data is context (gray), the new data is the one colored series.
// Bars are shares of each data set, so sets of different sizes compare directly.
export function DriftBars({ data, height = 200 }) {
  return (
    <>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barGap={2} barCategoryGap="18%">
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis dataKey="label" {...axisProps} interval="preserveStartEnd" minTickGap={24} />
          <YAxis {...axisProps} axisLine={false} width={44} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
          <Tooltip
            cursor={{ fill: "rgba(37,125,224,0.08)" }}
            content={
              <ChartTooltip
                render={(d) => (
                  <>
                    <strong>{d.label}</strong>
                    <span>Training data: {(d.reference * 100).toFixed(1)}%</span>
                    <span>New data: {(d.current * 100).toFixed(1)}%</span>
                  </>
                )}
              />
            }
          />
          <Bar dataKey="reference" name="Training data" fill={CONTEXT} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="current" name="New data" fill={SERIES} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
      <div className="chart-legend">
        <span><i style={{ background: CONTEXT }} /> Training data</span>
        <span><i style={{ background: SERIES }} /> New data</span>
        <span className="muted">Share of rows in each data set</span>
      </div>
    </>
  );
}
