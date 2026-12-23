import { useEffect, useMemo, useState } from "react";
import { adminApi } from "../api";
import type { ProvidersCatalogueResponse } from "../types";

interface Props {
  token: string;
  refreshTick: number;
  onAuthError: (err: unknown) => void;
}

export function ProvidersSection({ token, refreshTick, onAuthError }: Props) {
  const [data, setData] = useState<ProvidersCatalogueResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [providerFilter, setProviderFilter] = useState("all");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    adminApi
      .getProviders(token)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (cancelled) return;
        onAuthError(err);
        setError(err instanceof Error ? err.message : "Failed to load providers");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [token, refreshTick, onAuthError]);

  const filteredModels = useMemo(() => {
    if (!data) return [];
    const q = search.trim().toLowerCase();
    return data.models.filter((m) => {
      if (providerFilter !== "all" && m.provider !== providerFilter) return false;
      if (!q) return true;
      return (
        m.model.toLowerCase().includes(q) ||
        m.provider.toLowerCase().includes(q) ||
        m.task_suitability.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [data, search, providerFilter]);

  if (loading && !data) return <div className="card">Loading providers & models...</div>;
  if (error) return <div className="alert alert-error">{error}</div>;
  if (!data) return null;

  return (
    <>
      <div className="grid-3">
        {data.providers.map((p) => (
          <div className="card" key={p.name}>
            <div className="card-header">
              <h3 className="card-title mono">{p.name}</h3>
              <span className={`badge ${p.configured ? "badge-green" : "badge-gray"}`}>
                {p.configured ? "Configured" : "Not Configured"}
              </span>
            </div>
            <div className="row-inline" style={{ justifyContent: "space-between", marginBottom: 8 }}>
              <span className="muted">Health</span>
              <span className={`badge ${p.healthy ? "badge-green" : "badge-amber"}`}>
                {p.healthy ? "Healthy" : "Unavailable"}
              </span>
            </div>
            <div className="row-inline" style={{ justifyContent: "space-between", marginBottom: 8 }}>
              <span className="muted">Circuit Breaker</span>
              <span
                className={`badge ${
                  p.circuit_breaker.state.toUpperCase() === "CLOSED"
                    ? "badge-green"
                    : p.circuit_breaker.state.toUpperCase() === "OPEN"
                      ? "badge-red"
                      : "badge-amber"
                }`}
              >
                {p.circuit_breaker.state.toUpperCase()} ({p.circuit_breaker.failure_count}/
                {p.circuit_breaker.failure_threshold})
              </span>
            </div>
            <div className="row-inline" style={{ justifyContent: "space-between" }}>
              <span className="muted">Models Registered</span>
              <span>{p.model_count}</span>
            </div>
          </div>
        ))}
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Model Catalogue ({filteredModels.length})</h3>
          <div className="row-inline">
            <input
              className="input"
              style={{ width: 220 }}
              placeholder="Search model or task..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <select
              className="select"
              style={{ width: 150 }}
              value={providerFilter}
              onChange={(e) => setProviderFilter(e.target.value)}
            >
              <option value="all">All providers</option>
              {data.providers.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model ID</th>
                <th>Provider</th>
                <th>Context</th>
                <th>Streaming</th>
                <th>Task Suitability</th>
                <th>Input / 1M</th>
                <th>Output / 1M</th>
              </tr>
            </thead>
            <tbody>
              {filteredModels.map((m) => (
                <tr key={`${m.provider}:${m.model}`}>
                  <td className="mono">{m.model}</td>
                  <td>
                    <span className="mono">{m.provider}</span>{" "}
                    <span className={`badge ${m.configured ? "badge-green" : "badge-gray"}`}>
                      {m.configured ? "ready" : "off"}
                    </span>
                  </td>
                  <td>{m.context_window !== null ? m.context_window.toLocaleString() : "—"}</td>
                  <td>
                    <span className={`badge ${m.supports_streaming ? "badge-blue" : "badge-gray"}`}>
                      {m.supports_streaming ? "SSE" : "No"}
                    </span>
                  </td>
                  <td>
                    <div className="row-inline">
                      {m.task_suitability.map((t) => (
                        <span key={t} className="badge badge-gray">
                          {t}
                        </span>
                      ))}
                    </div>
                  </td>
                  <td className="mono">
                    {m.pricing.known && m.pricing.input_per_1m !== null
                      ? `$${m.pricing.input_per_1m.toFixed(4)}`
                      : "Unknown"}
                  </td>
                  <td className="mono">
                    {m.pricing.known && m.pricing.output_per_1m !== null
                      ? `$${m.pricing.output_per_1m.toFixed(4)}`
                      : "Unknown"}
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
