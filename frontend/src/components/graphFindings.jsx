import { useMemo, useState } from "react";
import { Badge, BulletList, Card, DataTable, Stat } from "./ui";

// Phase 7d: what a graph run found. The picture is a sample (at most 300 nodes) laid out once on
// the server. A network is read like a scatter plot, so only three hues are used (validated
// palette, all pairs); everything else is "Other" in grey. The legend and tooltips carry the names.

const HUES = ["#257de0", "#f47230", "#00b894"];
const OTHER = "#a3a9b3";
const EDGE = "#d5d9e0";

function colorKey(nodes, field) {
  const counts = new Map();
  nodes.forEach((n) => counts.set(n[field], (counts.get(n[field]) || 0) + 1));
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, HUES.length).map(([k]) => k);
  const color = new Map(top.map((k, i) => [k, HUES[i]]));
  return { color: (v) => color.get(v) || OTHER, legend: top.map((k, i) => ({ key: k, color: HUES[i], count: counts.get(k) })), other: counts.size > top.length };
}

export function GraphPicture({ picture, names = {}, labelField }) {
  const [by, setBy] = useState(labelField ? "label" : "community");
  const [hover, setHover] = useState(null);
  const nodes = picture?.nodes || [];
  const field = by === "label" ? "label" : "community";
  const key = useMemo(() => colorKey(nodes, field), [nodes, field]);
  if (!nodes.length) return null;
  const W = 640;
  const H = 400;
  const pad = 16;
  const maxRank = Math.max(...nodes.map((n) => n.pagerank), 1);
  const px = (n) => pad + n.x * (W - 2 * pad);
  const py = (n) => pad + n.y * (H - 2 * pad);
  const radius = (n) => 3 + 7 * Math.sqrt(n.pagerank / maxRank);
  const nameOf = (v) => (field === "community" ? names[v] ?? `Community ${Number(v) + 1}` : String(v));

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-3 text-sm">
        {labelField && (
          <label className="field inline">
            <span>Colour by</span>
            <select value={by} onChange={(e) => setBy(e.target.value)}>
              <option value="label">Prediction ({labelField})</option>
              <option value="community">Community</option>
            </select>
          </label>
        )}
        <span className="graph-legend">
          {key.legend.map((l) => (
            <span key={String(l.key)}>
              <i style={{ background: l.color }} /> {nameOf(l.key)} ({l.count})
            </span>
          ))}
          {key.other && (
            <span>
              <i style={{ background: OTHER }} /> Other
            </span>
          )}
        </span>
      </div>
      <div className="graph-frame">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Graph sample: ${nodes.length} nodes, bigger = more important`}>
          {picture.edges.map(([a, b], i) => (
            <line key={i} x1={px(nodes[a])} y1={py(nodes[a])} x2={px(nodes[b])} y2={py(nodes[b])} stroke={EDGE} strokeWidth={1} />
          ))}
          {nodes.map((n) => (
            <circle
              key={n.i}
              cx={px(n)}
              cy={py(n)}
              r={radius(n)}
              fill={key.color(n[field])}
              stroke="#ffffff"
              strokeWidth={2}
              onMouseEnter={() => setHover(n)}
              onMouseLeave={() => setHover(null)}
            >
              <title>{n.id}</title>
            </circle>
          ))}
        </svg>
        {hover && (
          <div className="graph-tip" style={{ left: `${(px(hover) / W) * 100}%`, top: `${(py(hover) / H) * 100}%` }}>
            <strong>{hover.id}</strong>
            <div>importance (PageRank) {hover.pagerank}</div>
            {hover.community !== null && hover.community !== undefined && <div>{nameOf(hover.community)}</div>}
            {hover.label !== undefined && <div>prediction: {String(hover.label)}{hover.known ? " (known)" : ""}</div>}
          </div>
        )}
      </div>
      <p className="muted m-0 mt-1 text-xs">
        {picture.sampled
          ? `A sample of ${nodes.length} of ${picture.total_nodes.toLocaleString()} nodes: the most important ones and some neighbours. `
          : ""}
        Bigger circle = more important (PageRank). Hover a node for details.
      </p>
    </div>
  );
}

function PreparedStats({ prepared }) {
  const g = prepared?.graph;
  if (!g) return null;
  return (
    <div className="stat-grid">
      <Stat label="Nodes" value={g.nodes.toLocaleString()} note={g.isolated_nodes ? `${g.isolated_nodes} without links` : undefined} />
      <Stat label="Links" value={g.edges.toLocaleString()} note={g.directed ? "with a direction" : "no direction"} />
      <Stat label="Average links per node" value={g.mean_degree} note={`max ${g.max_degree}`} />
      <Stat label="Connected parts" value={g.components} note={`largest holds ${(g.largest_component_share * 100).toFixed(0)}% of nodes`} />
    </div>
  );
}

export function GraphFindings({ graph }) {
  if (!graph?.task) return null;
  const join = graph.prepared?.node_table;
  if (graph.task === "insights") {
    const names = Object.fromEntries((graph.communities || []).map((c) => [c.community, c.name]));
    return (
      <>
        <Card
          title={`${graph.communities.length} communities found`}
          subtitle={graph.modularity_note}
          actions={<Badge tone="blue">modularity {graph.modularity}</Badge>}
        >
          <PreparedStats prepared={graph.prepared} />
          <GraphPicture picture={graph.picture} names={names} />
        </Card>
        <Card title="Communities" subtitle="Traits: what makes a community different from the whole graph (from the node table).">
          <div className="grid gap-3 md:grid-cols-2">
            {graph.communities.slice(0, 12).map((c) => (
              <div key={c.community} className="topic-card">
                <div className="flex items-center justify-between gap-2">
                  <strong>{c.name}</strong>
                  <Badge tone="neutral">{c.size.toLocaleString()} nodes</Badge>
                </div>
                <p className="muted m-0 mt-1 text-xs">{(c.internal_share * 100).toFixed(0)}% of its links stay inside</p>
                {c.traits?.length > 0 && <BulletList items={c.traits} />}
                {c.top_nodes?.length > 0 && <p className="m-0 mt-1 text-xs">Most important: {c.top_nodes.join(", ")}</p>}
              </div>
            ))}
          </div>
        </Card>
        <div className="grid gap-4 md:grid-cols-2">
          <Card title="Most important nodes" subtitle="PageRank: linked by many, or by important nodes.">
            <DataTable columns={["Node", "PageRank", "Links", "Community"]} rows={graph.important_nodes.map((n) => [n.node, n.pagerank, n.degree, n.community])} maxHeight={300} />
          </Card>
          <Card title="Bridges" subtitle="Nodes whose links spread over several communities (bridge score 0-1).">
            {graph.bridges?.length ? (
              <DataTable columns={["Node", "Bridge score", "Links"]} rows={graph.bridges.map((n) => [n.node, n.bridge_score, n.degree])} maxHeight={300} />
            ) : (
              <p className="muted m-0">Every node links within one community.</p>
            )}
          </Card>
        </div>
      </>
    );
  }
  if (graph.task === "link_prediction") {
    const s = graph.split || {};
    return (
      <Card
        title="Suggested new links"
        subtitle={`Tested honestly: ${s.test_edges?.toLocaleString()} ${s.by_time ? "newest" : "random"} links were removed before training, and the models had to find them again among the same number of pairs that were never linked.`}
      >
        <PreparedStats prepared={graph.prepared} />
        <GraphPicture picture={graph.picture} />
        <h3>Top suggestions (best model)</h3>
        <DataTable columns={["From", "To", "Score", "Rank"]} rows={(graph.examples || []).map((r) => [r.source, r.target, r.score, r.rank])} maxHeight={280} />
        <p className="muted m-0 mt-1 text-xs">
          The new dataset version has the top {graph.output?.k} suggestions for the {graph.output?.sources?.toLocaleString()} most active nodes.
        </p>
      </Card>
    );
  }
  return (
    <>
      <Card
        title={`Every node labelled: ${graph.label_column}`}
        subtitle={`${graph.labelled?.toLocaleString()} nodes had a known label (20% of them hidden for the final test); the model predicted the other ${(graph.output?.predicted ?? 0).toLocaleString()}.`}
      >
        <PreparedStats prepared={graph.prepared} />
        {join && (
          <p className="muted text-sm">
            Node table <strong>{join.name}</strong> v{join.version}: {join.graph_nodes_with_row.toLocaleString()} of{" "}
            {join.graph_nodes.toLocaleString()} nodes have a row; {join.table_rows_not_in_graph.toLocaleString()} table rows are not in the graph.
          </p>
        )}
        <GraphPicture picture={graph.picture} labelField={graph.label_column} />
      </Card>
      {graph.mistakes?.length > 0 && (
        <Card title="Mistakes on hidden nodes" subtitle="The most confident wrong answers: often nodes whose links point to another group.">
          <DataTable
            columns={["Node", "Known", "Predicted", "Confidence", "Links"]}
            rows={graph.mistakes.map((m) => [m.node, m.known, m.predicted, m.confidence ?? "-", m.degree])}
            maxHeight={280}
          />
        </Card>
      )}
    </>
  );
}
