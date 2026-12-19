import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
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
