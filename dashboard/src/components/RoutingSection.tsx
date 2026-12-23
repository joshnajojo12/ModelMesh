import { useCallback, useEffect, useState } from "react";
import { adminApi } from "../api";
import type {
  CacheStats,
  RoutingConfigResponse,
  RoutingDecisionPayload,
  RoutingProfileItem,
} from "../types";

interface Props {
  token: string;
  refreshTick: number;
  onAuthError: (err: unknown) => void;
}

export function RoutingSection({ token, refreshTick, onAuthError }: Props) {
  const [cfg, setCfg] = useState<RoutingConfigResponse | null>(null);
  const [profiles, setProfiles] = useState<RoutingProfileItem[]>([]);
  const [cacheStats, setCacheStats] = useState<CacheStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Cache invalidation filters
  const [invKeyId, setInvKeyId] = useState("");
  const [invModel, setInvModel] = useState("");
  const [invMessage, setInvMessage] = useState<string | null>(null);

  // Dry-run explain form
  const [explainModel, setExplainModel] = useState("auto:balanced");
  const [explainPrompt, setExplainPrompt] = useState("Write a Python function to parse CSV safely.");
  const [explainStream, setExplainStream] = useState(false);
  const [explainResult, setExplainResult] = useState<RoutingDecisionPayload | null>(null);
  const [explaining, setExplaining] = useState(false);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [cRes, pRes, csRes] = await Promise.all([
        adminApi.getRoutingConfig(token),
        adminApi.getRoutingProfiles(token),
        adminApi.getCacheStats(token),
      ]);
      setCfg(cRes);
      setProfiles(pRes.data);
      setCacheStats(csRes);
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Failed to load routing & reliability data");
    } finally {
      setLoading(false);
    }
  }, [token, onAuthError]);

  useEffect(() => {
    void loadAll();
  }, [loadAll, refreshTick]);

  async function handleInvalidate(e: React.FormEvent) {
    e.preventDefault();
    setInvMessage(null);
    setError(null);
    try {
      const res = await adminApi.invalidateCache(token, {
        key_id: invKeyId.trim() || null,
        model: invModel.trim() || null,
      });
      setInvMessage(`Removed ${res.removed} cache entry(s).`);
      const freshStats = await adminApi.getCacheStats(token);
      setCacheStats(freshStats);
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Failed to invalidate cache");
    }
  }

  async function handleExplain(e: React.FormEvent) {
    e.preventDefault();
    setExplaining(true);
    setError(null);
    try {
      const res = await adminApi.explainRouting(token, {
        model: explainModel,
        messages: [{ role: "user", content: explainPrompt }],
        stream: explainStream,
      });
      setExplainResult(res);
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Routing explain failed");
    } finally {
      setExplaining(false);
    }
  }

  if (loading && !cfg) return <div className="card">Loading routing & reliability...</div>;
  if (error && !cfg) return <div className="alert alert-error">{error}</div>;

  return (
    <>
      {error && <div className="alert alert-error">{error}</div>}

      {cfg && (
        <div className="grid-3">
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Routing Policy</h3>
            </div>
            <table>
              <tbody>
                <tr>
                  <td className="muted">Strategy</td>
                  <td className="mono">{cfg.routing.strategy}</td>
                </tr>
                <tr>
                  <td className="muted">Default Provider</td>
                  <td className="mono">{cfg.routing.default_provider}</td>
                </tr>
                <tr>
                  <td className="muted">Allow Mock</td>
                  <td>{String(cfg.routing.allow_mock)}</td>
                </tr>
                <tr>
                  <td className="muted">Lookback / Min Samples</td>
                  <td>
                    {cfg.routing.lookback_hours}h / {cfg.routing.min_samples}
                  </td>
                </tr>
                <tr>
                  <td className="muted">Expose Headers</td>
                  <td>{String(cfg.routing.expose_headers)}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Reliability Policy</h3>
            </div>
            <table>
              <tbody>
                <tr>
                  <td className="muted">Max Retry Attempts</td>
                  <td>{cfg.reliability.max_retry_attempts}</td>
                </tr>
                <tr>
                  <td className="muted">Request Deadline</td>
                  <td>{cfg.reliability.request_deadline_seconds}s</td>
                </tr>
                <tr>
                  <td className="muted">Max Fallbacks</td>
                  <td>{cfg.reliability.max_fallback_attempts}</td>
                </tr>
                <tr>
                  <td className="muted">Breaker Threshold</td>
                  <td>{cfg.reliability.circuit_breaker_failure_threshold} failures</td>
                </tr>
                <tr>
                  <td className="muted">Recovery / Half-Open</td>
                  <td>
                    {cfg.reliability.circuit_breaker_recovery_seconds}s /{" "}
                    {cfg.reliability.circuit_breaker_half_open_probes} probes
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Exact-Response Cache</h3>
              <span className={`badge ${cacheStats?.enabled ? "badge-green" : "badge-gray"}`}>
                {cacheStats?.enabled ? "Enabled" : "Disabled"}
              </span>
            </div>
            {cacheStats && (
              <>
                <div style={{ marginBottom: 10 }}>
                  <div>
                    Entries: <strong>{cacheStats.entries}</strong> / {cacheStats.max_entries} (TTL{" "}
                    {cacheStats.ttl_seconds}s)
                  </div>
                  <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                    Hits: {cacheStats.hits} | Misses: {cacheStats.misses} | Bypasses:{" "}
                    {cacheStats.bypasses} | Hit Rate: {(cacheStats.hit_rate * 100).toFixed(1)}%
                  </div>
                </div>
                <form onSubmit={(e) => void handleInvalidate(e)} className="row-inline">
                  <input
                    className="input"
                    style={{ width: 120 }}
                    placeholder="key_id (opt)"
                    value={invKeyId}
                    onChange={(e) => setInvKeyId(e.target.value)}
                  />
                  <input
                    className="input"
                    style={{ width: 130 }}
                    placeholder="model (opt)"
                    value={invModel}
                    onChange={(e) => setInvModel(e.target.value)}
                  />
                  <button className="btn btn-danger btn-sm" type="submit">
                    Invalidate Cache
                  </button>
                </form>
                {invMessage && (
                  <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                    {invMessage}
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Dry-Run Routing Explainer</h3>
          <span className="muted" style={{ fontSize: 12 }}>
            Evaluates RouterEngine without invoking providers
          </span>
        </div>
        <form onSubmit={(e) => void handleExplain(e)}>
          <div className="form-grid">
            <div>
              <label className="field-label">Model / Strategy Alias</label>
              <select
                className="select"
                value={explainModel}
                onChange={(e) => setExplainModel(e.target.value)}
              >
                <option value="auto">auto</option>
                <option value="auto:balanced">auto:balanced</option>
                <option value="auto:cheapest">auto:cheapest</option>
                <option value="auto:fastest">auto:fastest</option>
                <option value="auto:reliable">auto:reliable</option>
                <option value="auto:task_aware">auto:task_aware</option>
                {profiles.map((p) => (
                  <option key={`${p.provider}:${p.model}`} value={p.model}>
                    {p.model} ({p.provider})
                  </option>
                ))}
              </select>
            </div>
            <div style={{ gridColumn: "span 2" }}>
              <label className="field-label">Sample Prompt</label>
              <input
                className="input"
                value={explainPrompt}
                onChange={(e) => setExplainPrompt(e.target.value)}
                required
              />
            </div>
            <div style={{ display: "flex", alignItems: "flex-end", gap: 10 }}>
              <label className="row-inline" style={{ cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={explainStream}
                  onChange={(e) => setExplainStream(e.target.checked)}
                />
                <span>stream=true</span>
              </label>
              <button className="btn btn-primary" type="submit" disabled={explaining}>
                {explaining ? "Explaining..." : "Explain Route"}
              </button>
            </div>
          </div>
        </form>

        {explainResult && (
          <div style={{ marginTop: 14 }}>
            <div className="alert alert-success" style={{ marginBottom: 10 }}>
              <strong>
                Selected: {explainResult.selected_provider}/{explainResult.selected_model}
              </strong>{" "}
              | Strategy: <span className="mono">{explainResult.strategy || explainResult.routing_strategy}</span>{" "}
              | Task: <span className="mono">{explainResult.task_category ?? explainResult.task_type ?? "—"}</span>
              {explainResult.reason && <div style={{ marginTop: 4 }}>{explainResult.reason}</div>}
            </div>
            {explainResult.score_breakdown && explainResult.score_breakdown.length > 0 && (
              <pre className="pre-box" style={{ minHeight: 80 }}>
                {JSON.stringify(
                  {
                    fallback_candidates: explainResult.fallback_candidates,
                    score_breakdown: explainResult.score_breakdown,
                    filtered_out: explainResult.filtered_out,
                  },
                  null,
                  2,
                )}
              </pre>
            )}
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Live Candidate Telemetry Profiles ({profiles.length})</h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Provider / Model</th>
                <th>Configured</th>
                <th>Breaker</th>
                <th>Samples</th>
                <th>Success Rate</th>
                <th>Avg / P95 Latency</th>
                <th>Avg TTFT</th>
              </tr>
            </thead>
            <tbody>
              {profiles.map((p) => (
                <tr key={`${p.provider}:${p.model}`}>
                  <td className="mono">
                    {p.provider}/{p.model}
                  </td>
                  <td>
                    <span className={`badge ${p.is_configured ? "badge-green" : "badge-gray"}`}>
                      {p.is_configured ? "Configured" : "Off"}
                    </span>
                  </td>
                  <td>
                    <span
                      className={`badge ${
                        p.circuit_breaker_state.toUpperCase() === "CLOSED"
                          ? "badge-green"
                          : p.circuit_breaker_state.toUpperCase() === "OPEN"
                            ? "badge-red"
                            : "badge-amber"
                      }`}
                    >
                      {p.circuit_breaker_state.toUpperCase()}
                    </span>
                  </td>
                  <td>
                    {p.telemetry.sample_count}{" "}
                    {p.telemetry.cold_start && <span className="badge badge-gray">cold-start</span>}
                  </td>
                  <td>{(p.telemetry.success_rate * 100).toFixed(1)}%</td>
                  <td>
                    {p.telemetry.avg_latency_ms.toFixed(1)} / {p.telemetry.p95_latency_ms.toFixed(1)} ms
                  </td>
                  <td>
                    {p.telemetry.avg_ttft_ms !== null
                      ? `${p.telemetry.avg_ttft_ms.toFixed(1)} ms`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
