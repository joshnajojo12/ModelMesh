import { Fragment, useEffect, useState } from "react";
import { adminApi } from "../api";
import type { RequestLogItem } from "../types";

interface Props {
  token: string;
  refreshTick: number;
  onAuthError: (err: unknown) => void;
}

export function RequestLogsSection({ token, refreshTick, onAuthError }: Props) {
  const [items, setItems] = useState<RequestLogItem[]>([]);
  const [total, setTotal] = useState(0);
  const [limit] = useState(25);
  const [offset, setOffset] = useState(0);

  const [keyIdFilter, setKeyIdFilter] = useState("");
  const [providerFilter, setProviderFilter] = useState("");
  const [modelFilter, setModelFilter] = useState("");
  const [outcomeFilter, setOutcomeFilter] = useState("");
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    adminApi
      .listRequests(token, {
        limit,
        offset,
        key_id: keyIdFilter.trim() || undefined,
        provider: providerFilter.trim() || undefined,
        model: modelFilter.trim() || undefined,
        outcome: outcomeFilter.trim() || undefined,
        include_attempts: true,
      })
      .then((res) => {
        if (cancelled) return;
        setItems(res.data);
        setTotal(res.total);
      })
      .catch((err) => {
        if (cancelled) return;
        onAuthError(err);
        setError(err instanceof Error ? err.message : "Failed to load request logs");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [token, limit, offset, keyIdFilter, providerFilter, modelFilter, outcomeFilter, refreshTick, onAuthError]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Filter Request Logs</h3>
          <button
            className="btn btn-sm"
            onClick={() => {
              setKeyIdFilter("");
              setProviderFilter("");
              setModelFilter("");
              setOutcomeFilter("");
              setOffset(0);
            }}
          >
            Reset Filters
          </button>
        </div>
        <div className="form-grid">
          <div>
            <label className="field-label">Key ID</label>
            <input
              className="input"
              placeholder="key_..."
              value={keyIdFilter}
              onChange={(e) => {
                setKeyIdFilter(e.target.value);
                setOffset(0);
              }}
            />
          </div>
          <div>
            <label className="field-label">Provider</label>
            <input
              className="input"
              placeholder="mock / gemini / openrouter"
              value={providerFilter}
              onChange={(e) => {
                setProviderFilter(e.target.value);
                setOffset(0);
              }}
            />
          </div>
          <div>
            <label className="field-label">Selected Model</label>
            <input
              className="input"
              placeholder="mock-1"
              value={modelFilter}
              onChange={(e) => {
                setModelFilter(e.target.value);
                setOffset(0);
              }}
            />
          </div>
          <div>
            <label className="field-label">Outcome</label>
            <select
              className="select"
              value={outcomeFilter}
              onChange={(e) => {
                setOutcomeFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All outcomes</option>
              <option value="success">success</option>
              <option value="cache_hit">cache_hit</option>
              <option value="rate_limited">rate_limited</option>
              <option value="provider_error">provider_error</option>
              <option value="timeout">timeout</option>
              <option value="auth_error">auth_error</option>
            </select>
          </div>
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            Requests ({total.toLocaleString()} matching)
          </h3>
          <div className="row-inline">
            <button
              className="btn btn-sm"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
            >
              Prev
            </button>
            <span className="muted" style={{ fontSize: 12 }}>
              {total === 0 ? "0" : `${offset + 1}-${Math.min(total, offset + items.length)}`} of {total}
            </span>
            <button
              className="btn btn-sm"
              disabled={offset + limit >= total}
              onClick={() => setOffset(offset + limit)}
            >
              Next
            </button>
          </div>
        </div>

        {loading && items.length === 0 ? (
          <div className="muted">Loading request history...</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Created</th>
                  <th>Request ID</th>
                  <th>Route</th>
                  <th>Strategy / Cache</th>
                  <th>Outcome</th>
                  <th>Latency / TTFT</th>
                  <th>Tokens / Cost</th>
                  <th>Attempts</th>
                </tr>
              </thead>
              <tbody>
                {items.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="muted">
                      No matching request logs found.
                    </td>
                  </tr>
                ) : (
                  items.map((r) => {
                    const expanded = expandedId === r.request_id;
                    const attempts = r.attempts ?? [];
                    return (
                      <Fragment key={r.request_id}>
                        <tr>
                          <td className="mono" style={{ fontSize: 12 }}>
                            {r.created_at.slice(0, 19).replace("T", " ")}
                          </td>
                          <td>
                            <div className="mono" style={{ fontSize: 12 }}>
                              {r.request_id}
                            </div>
                            <div className="muted" style={{ fontSize: 11 }}>
                              {r.key_prefix ? `key: ${r.key_prefix}...` : "no persistent key"}
                            </div>
                          </td>
                          <td>
                            <div className="mono">{r.requested_model}</div>
                            <div className="muted mono" style={{ fontSize: 11 }}>
                              → {r.selected_provider ?? "?"}/{r.selected_model ?? "?"}
                            </div>
                          </td>
                          <td>
                            <span className="badge badge-gray">{r.routing_strategy ?? "—"}</span>{" "}
                            <span
                              className={`badge ${
                                r.cache_status === "hit"
                                  ? "badge-green"
                                  : r.cache_status === "miss"
                                    ? "badge-blue"
                                    : "badge-gray"
                              }`}
                            >
                              {r.cache_status ?? "—"}
                            </span>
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
                            {r.retry_count > 0 && (
                              <span className="badge badge-amber" style={{ marginLeft: 4 }}>
                                {r.retry_count} retry
                              </span>
                            )}
                            {r.fallback_used && (
                              <span className="badge badge-blue" style={{ marginLeft: 4 }}>
                                fallback
                              </span>
                            )}
                          </td>
                          <td>
                            {r.latency_ms.toFixed(1)} ms
                            <div className="muted" style={{ fontSize: 11 }}>
                              TTFT: {r.ttft_ms !== null ? `${r.ttft_ms.toFixed(1)} ms` : "—"}
                            </div>
                          </td>
                          <td>
                            {r.total_tokens !== null ? r.total_tokens : "—"}{" "}
                            <span className="muted" style={{ fontSize: 11 }}>
                              ({r.usage_source})
                            </span>
                            <div className="mono" style={{ fontSize: 11 }}>
                              {r.estimated_cost_usd !== null
                                ? `$${r.estimated_cost_usd.toFixed(6)}`
                                : r.cost_source}
                            </div>
                          </td>
                          <td>
                            <button
                              className="btn btn-sm"
                              onClick={() => setExpandedId(expanded ? null : r.request_id)}
                            >
                              {expanded ? "Hide" : `View (${attempts.length})`}
                            </button>
                          </td>
                        </tr>
                        {expanded && (
                          <tr>
                            <td colSpan={8} style={{ background: "#0e1523" }}>
                              {r.routing_reason && (
                                <div style={{ marginBottom: 8, fontSize: 12 }}>
                                  <strong>Routing Reason:</strong> {r.routing_reason}
                                </div>
                              )}
                              {attempts.length === 0 ? (
                                <div className="muted" style={{ fontSize: 12 }}>
                                  0 upstream provider attempts recorded (e.g., cache hit or early rejection).
                                </div>
                              ) : (
                                <table>
                                  <thead>
                                    <tr>
                                      <th>#</th>
                                      <th>Provider</th>
                                      <th>Model</th>
                                      <th>Fallback</th>
                                      <th>Outcome</th>
                                      <th>Status</th>
                                      <th>Latency</th>
                                      <th>Error Type</th>
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {attempts.map((a) => (
                                      <tr key={a.attempt_number}>
                                        <td>{a.attempt_number}</td>
                                        <td className="mono">{a.provider}</td>
                                        <td className="mono">{a.model}</td>
                                        <td>{a.is_fallback ? "Yes" : "No"}</td>
                                        <td>{a.outcome}</td>
                                        <td>{a.status_code ?? "—"}</td>
                                        <td>{a.latency_ms.toFixed(1)} ms</td>
                                        <td className="mono">{a.error_type ?? "—"}</td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              )}
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
