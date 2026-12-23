import { useEffect, useState } from "react";
import { adminApi } from "../api";
import type { APIKeyRecord, KeyUsageResponse, QuotaStatus, UsageSummaryResponse } from "../types";

interface Props {
  token: string;
  refreshTick: number;
  onAuthError: (err: unknown) => void;
}

function QuotaBar({ label, quota }: { label: string; quota: QuotaStatus }) {
  const pct = quota.limit > 0 ? Math.min(100, Math.round((quota.used / quota.limit) * 100)) : 0;
  return (
    <div style={{ marginBottom: 10 }}>
      <div className="row-inline" style={{ justifyContent: "space-between", marginBottom: 4 }}>
        <span>{label}</span>
        <span className="mono" style={{ fontSize: 12 }}>
          {quota.used.toLocaleString()} / {quota.limit.toLocaleString()} ({pct}%)
        </span>
      </div>
      <div className="progress-track">
        <div
          className="progress-fill"
          style={{
            width: `${pct}%`,
            background: pct >= 90 ? "#ef4444" : pct >= 70 ? "#f59e0b" : "#3b82f6",
          }}
        />
      </div>
    </div>
  );
}

export function UsageSection({ token, refreshTick, onAuthError }: Props) {
  const [rangeHours, setRangeHours] = useState<number>(24);
  const [summary, setSummary] = useState<UsageSummaryResponse | null>(null);
  const [keys, setKeys] = useState<APIKeyRecord[]>([]);
  const [selectedKeyId, setSelectedKeyId] = useState<string>("");
  const [keyUsage, setKeyUsage] = useState<KeyUsageResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    const startIso =
      rangeHours > 0 ? new Date(Date.now() - rangeHours * 3600 * 1000).toISOString() : undefined;

    Promise.all([
      adminApi.getUsageSummary(token, startIso ? { start: startIso } : {}),
      adminApi.listKeys(token, true),
    ])
      .then(([sumRes, keysRes]) => {
        if (cancelled) return;
        setSummary(sumRes);
        setKeys(keysRes.data);
        if (!selectedKeyId && keysRes.data.length > 0) {
          setSelectedKeyId(keysRes.data[0].id);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        onAuthError(err);
        setError(err instanceof Error ? err.message : "Failed to load usage analytics");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [token, rangeHours, refreshTick, onAuthError, selectedKeyId]);

  useEffect(() => {
    if (!selectedKeyId) {
      setKeyUsage(null);
      return;
    }
    let cancelled = false;
    adminApi
      .getKeyUsage(token, selectedKeyId)
      .then((res) => {
        if (!cancelled) setKeyUsage(res);
      })
      .catch((err) => {
        if (!cancelled) onAuthError(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, selectedKeyId, refreshTick, onAuthError]);

  if (loading && !summary) return <div className="card">Loading usage & cost summary...</div>;
  if (error) return <div className="alert alert-error">{error}</div>;
  if (!summary) return null;

  const providerEntries = Object.entries(summary.by_provider);
  const modelEntries = Object.entries(summary.by_model);
  const maxProvTokens = Math.max(1, ...providerEntries.map(([, v]) => v.total_tokens));

  return (
    <>
      <div className="row-inline" style={{ justifyContent: "space-between" }}>
        <span className="muted">
          Reported tokens: {summary.reported_tokens.toLocaleString()} | Estimated tokens:{" "}
          {summary.estimated_tokens.toLocaleString()} | Unknown-cost requests:{" "}
          {summary.unknown_cost_requests}
        </span>
        <div className="row-inline">
          {[
            { label: "1h", hours: 1 },
            { label: "24h", hours: 24 },
            { label: "7d", hours: 168 },
            { label: "All", hours: 0 },
          ].map((opt) => (
            <button
              key={opt.label}
              className={`btn btn-sm ${rangeHours === opt.hours ? "btn-primary" : ""}`}
              onClick={() => setRangeHours(opt.hours)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid-kpis">
        <div className="card">
          <div className="kpi-label">Requests</div>
          <div className="kpi-value">{summary.total_requests.toLocaleString()}</div>
          <div className="kpi-sub">
            Retry rate {(summary.retry_rate * 100).toFixed(1)}% | Fallback{" "}
            {(summary.fallback_rate * 100).toFixed(1)}%
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Total Tokens</div>
          <div className="kpi-value">{summary.total_tokens.toLocaleString()}</div>
          <div className="kpi-sub">
            {summary.reported_tokens.toLocaleString()} reported /{" "}
            {summary.estimated_tokens.toLocaleString()} estimated
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Estimated USD Spend</div>
          <div className="kpi-value">${summary.total_estimated_cost_usd.toFixed(6)}</div>
          <div className="kpi-sub">{summary.unknown_cost_requests} requests with unknown pricing</div>
        </div>
        <div className="card">
          <div className="kpi-label">Average Latency</div>
          <div className="kpi-value">{summary.avg_latency_ms.toFixed(1)} ms</div>
          <div className="kpi-sub">
            {summary.success_count} success / {summary.failure_count} other
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Breakdown by Provider</h3>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Provider</th>
                  <th>Reqs</th>
                  <th>Tokens (Rep / Est)</th>
                  <th>Est Cost</th>
                </tr>
              </thead>
              <tbody>
                {providerEntries.length === 0 ? (
                  <tr>
                    <td colSpan={4} className="muted">
                      No provider usage in range.
                    </td>
                  </tr>
                ) : (
                  providerEntries.map(([prov, stats]) => (
                    <tr key={prov}>
                      <td>
                        <div className="mono">{prov}</div>
                        <div className="progress-track" style={{ marginTop: 4 }}>
                          <div
                            className="progress-fill"
                            style={{ width: `${Math.round((stats.total_tokens / maxProvTokens) * 100)}%` }}
                          />
                        </div>
                      </td>
                      <td>{stats.total_requests}</td>
                      <td>
                        {stats.total_tokens.toLocaleString()}
                        <div className="muted" style={{ fontSize: 11 }}>
                          {stats.reported_tokens} rep / {stats.estimated_tokens} est
                        </div>
                      </td>
                      <td className="mono">${stats.total_estimated_cost_usd.toFixed(6)}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Per-Key Quota Consumption</h3>
            <select
              className="select"
              style={{ width: 220 }}
              value={selectedKeyId}
              onChange={(e) => setSelectedKeyId(e.target.value)}
            >
              {keys.length === 0 && <option value="">No issued keys</option>}
              {keys.map((k) => (
                <option key={k.id} value={k.id}>
                  {k.name} ({k.key_prefix}...)
                </option>
              ))}
            </select>
          </div>
          {keyUsage ? (
            <>
              <QuotaBar label="Requests / Minute" quota={keyUsage.quotas.requests_per_minute} />
              <QuotaBar label="Tokens / Minute" quota={keyUsage.quotas.tokens_per_minute} />
              <QuotaBar label="Daily Token Quota" quota={keyUsage.quotas.daily_token_limit} />
              <QuotaBar label="Monthly Token Quota" quota={keyUsage.quotas.monthly_token_limit} />
            </>
          ) : (
            <div className="muted">Select an issued API key to inspect live UTC quota windows.</div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Breakdown by Model</h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Requests</th>
                <th>Success</th>
                <th>Reported Tokens</th>
                <th>Estimated Tokens</th>
                <th>Unknown Pricing Reqs</th>
                <th>Estimated Cost</th>
                <th>Avg Latency</th>
              </tr>
            </thead>
            <tbody>
              {modelEntries.length === 0 ? (
                <tr>
                  <td colSpan={8} className="muted">
                    No model usage recorded.
                  </td>
                </tr>
              ) : (
                modelEntries.map(([mod, stats]) => (
                  <tr key={mod}>
                    <td className="mono">{mod}</td>
                    <td>{stats.total_requests}</td>
                    <td>{stats.success_count}</td>
                    <td>{stats.reported_tokens.toLocaleString()}</td>
                    <td>{stats.estimated_tokens.toLocaleString()}</td>
                    <td>{stats.unknown_cost_requests}</td>
                    <td className="mono">${stats.total_estimated_cost_usd.toFixed(6)}</td>
                    <td>{stats.avg_latency_ms.toFixed(1)} ms</td>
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
