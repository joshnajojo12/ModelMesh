import { useEffect, useState } from "react";
import { adminApi } from "../api";
import type { APIKeyRecord, PlaygroundTelemetry, ProviderModelEntry } from "../types";

interface Props {
  token: string;
  onAuthError: (err: unknown) => void;
}

const STRATEGY_ALIASES = [
  "auto",
  "auto:balanced",
  "auto:cheapest",
  "auto:fastest",
  "auto:reliable",
  "auto:task_aware",
];

export function PlaygroundSection({ token, onAuthError }: Props) {
  const [models, setModels] = useState<ProviderModelEntry[]>([]);
  const [keys, setKeys] = useState<APIKeyRecord[]>([]);

  const [selectedModel, setSelectedModel] = useState("auto");
  const [systemPrompt, setSystemPrompt] = useState("You are a concise, helpful engineering assistant.");
  const [userPrompt, setUserPrompt] = useState("Explain how circuit breakers protect an LLM gateway in 3 bullet points.");
  const [stream, setStream] = useState(true);
  const [temperature, setTemperature] = useState("0.2");
  const [maxTokens, setMaxTokens] = useState("256");
  const [bypassCache, setBypassCache] = useState(false);
  const [scopeKeyId, setScopeKeyId] = useState("");

  const [outputText, setOutputText] = useState("");
  const [telemetry, setTelemetry] = useState<PlaygroundTelemetry | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([adminApi.getProviders(token), adminApi.listKeys(token, false)])
      .then(([pRes, kRes]) => {
        if (cancelled) return;
        setModels(pRes.models);
        setKeys(kRes.data);
      })
      .catch((err) => {
        if (!cancelled) onAuthError(err);
      });
    return () => {
      cancelled = true;
    };
  }, [token, onAuthError]);

  async function handleRun(e: React.FormEvent) {
    e.preventDefault();
    if (!userPrompt.trim()) return;
    setRunning(true);
    setError(null);
    setOutputText("");
    setTelemetry(null);

    const messages: Array<{ role: string; content: string }> = [];
    if (systemPrompt.trim()) {
      messages.push({ role: "system", content: systemPrompt.trim() });
    }
    messages.push({ role: "user", content: userPrompt.trim() });

    const basePayload = {
      model: selectedModel,
      messages,
      temperature: Number(temperature),
      max_tokens: Number(maxTokens) || 256,
      bypass_cache: bypassCache,
      key_id: scopeKeyId || null,
    };

    try {
      if (stream) {
        await adminApi.playgroundStream(
          token,
          { ...basePayload, stream: true },
          {
            onDelta: (piece) => {
              setOutputText((prev) => prev + piece);
            },
            onTelemetry: (tel) => {
              setTelemetry(tel);
            },
          },
        );
      } else {
        const res = await adminApi.playgroundChat(token, { ...basePayload, stream: false });
        const content = res.response.choices?.[0]?.message?.content ?? "";
        setOutputText(content);
        setTelemetry(res.telemetry);
      }
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Playground execution failed");
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="grid-2">
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Request Composer</h3>
          <span className="muted" style={{ fontSize: 12 }}>
            Executes via RouterEngine + Cache + ReliabilityExecutor
          </span>
        </div>

        <form onSubmit={(e) => void handleRun(e)} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="form-grid">
            <div>
              <label className="field-label">Model or Routing Alias</label>
              <select
                className="select"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
              >
                <optgroup label="Auto Routing Strategies">
                  {STRATEGY_ALIASES.map((alias) => (
                    <option key={alias} value={alias}>
                      {alias}
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Registered Models">
                  {models.map((m) => (
                    <option key={`${m.provider}:${m.model}`} value={m.model}>
                      {m.model} ({m.provider}
                      {m.configured ? "" : " - unconfigured"})
                    </option>
                  ))}
                </optgroup>
              </select>
            </div>

            <div>
              <label className="field-label">Key Scope (optional)</label>
              <select
                className="select"
                value={scopeKeyId}
                onChange={(e) => setScopeKeyId(e.target.value)}
              >
                <option value="">Admin Playground Scope (no gateway quota)</option>
                {keys.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.name} ({k.key_prefix}...)
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="form-grid">
            <div>
              <label className="field-label">Temperature</label>
              <input
                className="input"
                type="number"
                step="0.1"
                min="0"
                max="2"
                value={temperature}
                onChange={(e) => setTemperature(e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Max Tokens</label>
              <input
                className="input"
                type="number"
                min="1"
                value={maxTokens}
                onChange={(e) => setMaxTokens(e.target.value)}
              />
            </div>
            <div style={{ display: "flex", alignItems: "flex-end", gap: 14, paddingBottom: 6 }}>
              <label className="row-inline" style={{ cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={stream}
                  onChange={(e) => setStream(e.target.checked)}
                />
                <span>Stream SSE</span>
              </label>
              <label className="row-inline" style={{ cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={bypassCache}
                  onChange={(e) => setBypassCache(e.target.checked)}
                />
                <span>Bypass Cache</span>
              </label>
            </div>
          </div>

          <div>
            <label className="field-label">System Prompt</label>
            <textarea
              className="textarea"
              rows={2}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </div>

          <div>
            <label className="field-label">User Prompt</label>
            <textarea
              className="textarea"
              rows={4}
              value={userPrompt}
              onChange={(e) => setUserPrompt(e.target.value)}
              required
            />
          </div>

          <div className="row-inline">
            <button className="btn btn-primary" type="submit" disabled={running}>
              {running ? "Running..." : stream ? "Send Streaming Request" : "Send Request"}
            </button>
          </div>
        </form>

        {error && (
          <div className="alert alert-error" style={{ marginTop: 12 }}>
            {error}
          </div>
        )}

        <div style={{ marginTop: 14 }}>
          <label className="field-label">Assistant Output</label>
          <pre className="pre-box">{outputText || (running ? "Waiting for response..." : "—")}</pre>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Telemetry & Routing Inspector</h3>
          {telemetry && (
            <span
              className={`badge ${
                telemetry.cache_status === "hit"
                  ? "badge-green"
                  : telemetry.cache_status === "miss"
                    ? "badge-blue"
                    : "badge-gray"
              }`}
            >
              Cache: {telemetry.cache_status.toUpperCase()}
            </span>
          )}
        </div>

        {!telemetry ? (
          <div className="muted">
            Run a completion in the Playground to inspect RoutingDecision, provider/model selection,
            cache status, latency, TTFT, token breakdown, and estimated USD cost.
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <table>
              <tbody>
                <tr>
                  <td className="muted">Request ID</td>
                  <td className="mono">{telemetry.request_id}</td>
                </tr>
                <tr>
                  <td className="muted">Provider / Model</td>
                  <td className="mono">
                    {telemetry.provider ?? "—"} / {telemetry.model ?? "—"}
                  </td>
                </tr>
                <tr>
                  <td className="muted">Routing Strategy</td>
                  <td className="mono">{telemetry.routing_strategy ?? "—"}</td>
                </tr>
                <tr>
                  <td className="muted">Latency / TTFT</td>
                  <td>
                    {telemetry.latency_ms.toFixed(1)} ms /{" "}
                    {telemetry.ttft_ms !== null ? `${telemetry.ttft_ms.toFixed(1)} ms` : "n/a"}
                  </td>
                </tr>
                <tr>
                  <td className="muted">Tokens ({telemetry.usage_source})</td>
                  <td>
                    prompt: {telemetry.usage.prompt_tokens ?? "—"} | completion:{" "}
                    {telemetry.usage.completion_tokens ?? "—"} | total:{" "}
                    {telemetry.usage.total_tokens ?? "—"}
                  </td>
                </tr>
                <tr>
                  <td className="muted">Estimated Cost ({telemetry.cost_source})</td>
                  <td className="mono">
                    {telemetry.estimated_cost_usd !== null
                      ? `$${telemetry.estimated_cost_usd.toFixed(8)}`
                      : "Unknown"}
                  </td>
                </tr>
                <tr>
                  <td className="muted">Reliability</td>
                  <td>
                    retries: {telemetry.retry_count} | fallback used:{" "}
                    {telemetry.fallback_used ? "Yes" : "No"}
                  </td>
                </tr>
              </tbody>
            </table>

            {telemetry.routing_decision && (
              <div>
                <div className="field-label">Routing Decision & Score Breakdown</div>
                <pre className="pre-box" style={{ minHeight: 80 }}>
                  {JSON.stringify(telemetry.routing_decision, null, 2)}
                </pre>
              </div>
            )}

            {telemetry.attempts.length > 0 && (
              <div>
                <div className="field-label">Upstream Attempts</div>
                <table>
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Provider</th>
                      <th>Model</th>
                      <th>Outcome</th>
                      <th>Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {telemetry.attempts.map((a) => (
                      <tr key={a.attempt_number}>
                        <td>{a.attempt_number}</td>
                        <td className="mono">{a.provider}</td>
                        <td className="mono">{a.model}</td>
                        <td>{a.outcome}</td>
                        <td>{a.latency_ms.toFixed(1)} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
