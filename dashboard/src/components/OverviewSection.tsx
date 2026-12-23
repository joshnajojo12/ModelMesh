import { useEffect, useState } from "react";
import { adminApi } from "../api";
import type { OverviewResponse, OverviewTimeseriesPoint } from "../types";

interface Props {
  token: string;
  refreshTick: number;
  onAuthError: (err: unknown) => void;
}

function formatUsd(val: number | null | undefined): string {
  if (val === null || val === undefined) return "Unknown";
  return `$${val.toFixed(val > 0 && val < 0.01 ? 6 : 4)}`;
}

function formatNumber(val: number | null | undefined): string {
  if (val === null || val === undefined) return "0";
  return val.toLocaleString();
}

function TrafficChart({ points }: { points: OverviewTimeseriesPoint[] }) {
  if (points.length === 0) {
    return <div className="muted">No request telemetry recorded in this window.</div>;
  }

  const width = 760;
  const height = 210;
  const padL = 42;
  const padR = 16;
  const padT = 14;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxReq = Math.max(1, ...points.map((p) => p.requests));
  const barSlot = plotW / Math.max(1, points.length);
  const barW = Math.max(4, Math.min(26, barSlot * 0.68));

  const firstLabel = points[0]?.bucket_start.slice(5, 16).replace("T", " ") ?? "";
  const midPoint = points[Math.floor(points.length / 2)];
  const midLabel = midPoint ? midPoint.bucket_start.slice(5, 16).replace("T", " ") : "";
  const lastLabel = points[points.length - 1]?.bucket_start.slice(5, 16).replace("T", " ") ?? "";

  return (
    <div style={{ width: "100%", overflowX: "auto" }}>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", height: "auto", display: "block" }}>
        {[0, 0.5, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          const label = Math.round(maxReq * frac);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#243149" strokeDasharray="3 3" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#93a4bf" fontSize="10">
                {label}
              </text>
            </g>
          );
        })}

        {points.map((pt, idx) => {
          const cx = padL + idx * barSlot + barSlot / 2;
          const x = cx - barW / 2;
          const reqH = (pt.requests / maxReq) * plotH;
          const errH = (pt.errors / maxReq) * plotH;
          const hitH = (pt.cache_hits / maxReq) * plotH;
          return (
            <g key={pt.bucket_start}>
              <title>
                {`${pt.bucket_start}\nRequests: ${pt.requests}\nErrors: ${pt.errors}\nCache Hits: ${pt.cache_hits}\nTokens: ${pt.tokens}\nEst Cost: ${formatUsd(pt.estimated_cost_usd)}`}
              </title>
              <rect
                x={x}
                y={padT + plotH - reqH}
                width={barW}
                height={Math.max(0, reqH)}
                rx={2}
                fill="#3b82f6"
                opacity={0.85}
              />
              {hitH > 0 && (
                <rect
                  x={x}
                  y={padT + plotH - hitH}
                  width={barW}
                  height={hitH}
                  rx={2}
                  fill="#10b981"
                  opacity={0.95}
                />
              )}
              {errH > 0 && (
                <rect
                  x={x}
                  y={padT + plotH - errH}
                  width={barW}
                  height={errH}
                  rx={2}
                  fill="#ef4444"
                />
              )}
            </g>
          );
        })}

        <text x={padL} y={height - 6} textAnchor="start" fill="#93a4bf" fontSize="10">
          {firstLabel}
        </text>
        {points.length > 2 && (
          <text x={padL + plotW / 2} y={height - 6} textAnchor="middle" fill="#93a4bf" fontSize="10">
            {midLabel}
          </text>
        )}
        <text x={width - padR} y={height - 6} textAnchor="end" fill="#93a4bf" fontSize="10">
          {lastLabel}
        </text>
      </svg>
      <div className="row-inline muted" style={{ fontSize: 12, marginTop: 6 }}>
        <span>■ Blue: Requests</span>
        <span>■ Green: Cache Hits</span>
        <span>■ Red: Errors</span>
      </div>
    </div>
  );
}

export function OverviewSection({ token, refreshTick, onAuthError }: Props) {
  const [hours, setHours] = useState(24);
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    adminApi
      .getOverview(token, hours)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (cancelled) return;
        onAuthError(err);
        setError(err instanceof Error ? err.message : "Failed to load overview");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [token, hours, refreshTick, onAuthError]);

  if (loading && !data) return <div className="card">Loading overview metrics...</div>;
  if (error) return <div className="alert alert-error">{error}</div>;
  if (!data) return null;

  const { kpis, providers, cache } = data;

  return (
    <>
      <div className="row-inline" style={{ justifyContent: "space-between" }}>
        <span className="muted">
          Window: {data.window.bucket_minutes}m buckets | Active Keys: {kpis.active_keys_count} /{" "}
          {kpis.total_keys_count}
        </span>
        <div className="row-inline">
          {[6, 24, 72, 168].map((h) => (
            <button
              key={h}
              className={`btn btn-sm ${hours === h ? "btn-primary" : ""}`}
              onClick={() => setHours(h)}
            >
              {h <= 24 ? `${h}h` : `${h / 24}d`}
            </button>
          ))}
        </div>
      </div>

      <div className="grid-kpis">
        <div className="card">
          <div className="kpi-label">Total Requests</div>
          <div className="kpi-value">{formatNumber(kpis.total_requests)}</div>
          <div className="kpi-sub">
            {kpis.success_count} ok / {kpis.failure_count} failed
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Total Tokens</div>
          <div className="kpi-value">{formatNumber(kpis.total_tokens)}</div>
          <div className="kpi-sub">
            {formatNumber(kpis.reported_tokens)} reported / {formatNumber(kpis.estimated_tokens)} est
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Estimated Cost</div>
          <div className="kpi-value">{formatUsd(kpis.total_estimated_cost_usd)}</div>
          <div className="kpi-sub">{kpis.unknown_cost_requests} unknown-pricing reqs</div>
        </div>
        <div className="card">
          <div className="kpi-label">Success Rate</div>
          <div className="kpi-value">{(kpis.success_rate * 100).toFixed(1)}%</div>
          <div className="kpi-sub">
            {providers.healthy}/{providers.total} healthy providers
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Avg Latency</div>
          <div className="kpi-value">{kpis.avg_latency_ms.toFixed(1)} ms</div>
          <div className="kpi-sub">
            TTFT: {kpis.avg_ttft_ms !== null ? `${kpis.avg_ttft_ms.toFixed(1)} ms` : "n/a"}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Exact Cache Hit Rate</div>
          <div className="kpi-value">{(kpis.cache_hit_rate * 100).toFixed(1)}%</div>
          <div className="kpi-sub">
            {cache.enabled ? `${cache.entries}/${cache.max_entries} entries` : "Cache disabled"}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Request Volume & Cache Hits</h3>
            <span className="muted" style={{ fontSize: 12 }}>
              Hover bars for tokens & cost
            </span>
          </div>
          <TrafficChart points={data.timeseries} />
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Providers & Circuit Breakers</h3>
            <span className="badge badge-gray">
              OPEN: {providers.open_breakers} | HALF_OPEN: {providers.half_open_breakers}
            </span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Provider</th>
                  <th>Configured</th>
                  <th>Health</th>
                  <th>Breaker</th>
                  <th>Failures</th>
                </tr>
              </thead>
              <tbody>
                {providers.items.map((p) => (
                  <tr key={p.name}>
                    <td className="mono">{p.name}</td>
                    <td>
                      <span className={`badge ${p.configured ? "badge-green" : "badge-gray"}`}>
                        {p.configured ? "Configured" : "Unconfigured"}
                      </span>
                    </td>
                    <td>
                      <span className={`badge ${p.healthy ? "badge-green" : "badge-amber"}`}>
                        {p.healthy ? "Healthy" : "Unavailable"}
                      </span>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          p.circuit_breaker.state.toUpperCase() === "CLOSED"
                            ? "badge-green"
                            : p.circuit_breaker.state.toUpperCase() === "OPEN"
                              ? "badge-red"
                              : "badge-amber"
                        }`}
                      >
                        {p.circuit_breaker.state.toUpperCase()}
                      </span>
                    </td>
                    <td>
                      {p.circuit_breaker.failure_count} / {p.circuit_breaker.failure_threshold}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Recent Requests Snapshot</h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Request ID</th>
                <th>Requested</th>
                <th>Selected</th>
                <th>Outcome</th>
                <th>Cache</th>
                <th>Latency</th>
                <th>Tokens</th>
                <th>Cost</th>
              </tr>
            </thead>
            <tbody>
              {data.recent_requests.length === 0 ? (
                <tr>
                  <td colSpan={9} className="muted">
                    No requests logged yet.
                  </td>
                </tr>
              ) : (
                data.recent_requests.map((r) => (
                  <tr key={r.request_id}>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {r.created_at.slice(0, 19).replace("T", " ")}
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {r.request_id}
                    </td>
                    <td className="mono">{r.requested_model}</td>
                    <td className="mono">
                      {r.selected_provider ? `${r.selected_provider}/${r.selected_model}` : "—"}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          r.status_code < 400
                            ? "badge-green"
                            : r.status_code === 429
                              ? "badge-amber"
                              : "badge-red"
                        }`}
                      >
                        {r.outcome} ({r.status_code})
                      </span>
                    </td>
                    <td>
                      <span className="badge badge-gray">{r.cache_status ?? "—"}</span>
                    </td>
                    <td>{r.latency_ms.toFixed(1)} ms</td>
                    <td>{r.total_tokens ?? "—"}</td>
                    <td>{formatUsd(r.estimated_cost_usd)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
