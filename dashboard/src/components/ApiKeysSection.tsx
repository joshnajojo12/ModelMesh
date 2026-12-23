import { useCallback, useEffect, useState } from "react";
import { adminApi } from "../api";
import type { APIKeyRecord } from "../types";

interface Props {
  token: string;
  refreshTick: number;
  onAuthError: (err: unknown) => void;
}

function keyStatus(k: APIKeyRecord): { label: string; cls: string } {
  if (k.revoked_at) return { label: "Revoked", cls: "badge-red" };
  if (k.expires_at && new Date(k.expires_at).getTime() <= Date.now()) {
    return { label: "Expired", cls: "badge-amber" };
  }
  return { label: "Active", cls: "badge-green" };
}

export function ApiKeysSection({ token, refreshTick, onAuthError }: Props) {
  const [keys, setKeys] = useState<APIKeyRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [oneTimeSecret, setOneTimeSecret] = useState<{ label: string; rawKey: string } | null>(null);
  const [copied, setCopied] = useState(false);

  // Create form state
  const [name, setName] = useState("");
  const [expiresAt, setExpiresAt] = useState("");
  const [rpm, setRpm] = useState("60");
  const [tpm, setTpm] = useState("60000");
  const [dailyLimit, setDailyLimit] = useState("500000");
  const [monthlyLimit, setMonthlyLimit] = useState("5000000");
  const [submitting, setSubmitting] = useState(false);

  // Inline edit state
  const [editing, setEditing] = useState<APIKeyRecord | null>(null);
  const [editName, setEditName] = useState("");
  const [editRpm, setEditRpm] = useState("");
  const [editTpm, setEditTpm] = useState("");
  const [editDaily, setEditDaily] = useState("");
  const [editMonthly, setEditMonthly] = useState("");

  const loadKeys = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await adminApi.listKeys(token, true);
      setKeys(res.data);
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Failed to load API keys");
    } finally {
      setLoading(false);
    }
  }, [token, onAuthError]);

  useEffect(() => {
    void loadKeys();
  }, [loadKeys, refreshTick]);

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    setSubmitting(true);
    setError(null);
    try {
      const res = await adminApi.createKey(token, {
        name: name.trim(),
        expires_at: expiresAt ? new Date(expiresAt).toISOString() : null,
        requests_per_minute: Number(rpm) || undefined,
        tokens_per_minute: Number(tpm) || undefined,
        daily_token_limit: Number(dailyLimit) || undefined,
        monthly_token_limit: Number(monthlyLimit) || undefined,
      });
      setOneTimeSecret({ label: `New key created for "${res.key.name}"`, rawKey: res.api_key });
      setCopied(false);
      setName("");
      setExpiresAt("");
      await loadKeys();
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Failed to create key");
    } finally {
      setSubmitting(false);
    }
  }

  function startEdit(k: APIKeyRecord) {
    setEditing(k);
    setEditName(k.name);
    setEditRpm(String(k.requests_per_minute));
    setEditTpm(String(k.tokens_per_minute));
    setEditDaily(String(k.daily_token_limit));
    setEditMonthly(String(k.monthly_token_limit));
  }

  async function handleSaveEdit(e: React.FormEvent) {
    e.preventDefault();
    if (!editing) return;
    setError(null);
    try {
      await adminApi.updateKey(token, editing.id, {
        name: editName.trim() || undefined,
        requests_per_minute: Number(editRpm),
        tokens_per_minute: Number(editTpm),
        daily_token_limit: Number(editDaily),
        monthly_token_limit: Number(editMonthly),
      });
      setEditing(null);
      await loadKeys();
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Failed to update key");
    }
  }

  async function handleRotate(k: APIKeyRecord) {
    setError(null);
    try {
      const res = await adminApi.rotateKey(token, k.id);
      setOneTimeSecret({
        label: `Rotated "${k.name}" (old key ${res.revoked_key_id} revoked)`,
        rawKey: res.api_key,
      });
      setCopied(false);
      await loadKeys();
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Failed to rotate key");
    }
  }

  async function handleRevoke(k: APIKeyRecord) {
    setError(null);
    try {
      await adminApi.revokeKey(token, k.id);
      await loadKeys();
    } catch (err) {
      onAuthError(err);
      setError(err instanceof Error ? err.message : "Failed to revoke key");
    }
  }

  async function copySecret() {
    if (!oneTimeSecret) return;
    try {
      await navigator.clipboard.writeText(oneTimeSecret.rawKey);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  }

  return (
    <>
      {error && <div className="alert alert-error">{error}</div>}

      {oneTimeSecret && (
        <div className="alert alert-success">
          <div className="row-inline" style={{ justifyContent: "space-between" }}>
            <strong>{oneTimeSecret.label}</strong>
            <button className="btn btn-sm" onClick={() => setOneTimeSecret(null)}>
              Dismiss
            </button>
          </div>
          <p style={{ margin: "6px 0" }}>
            Copy this gateway key now. For security, raw keys are hashed and never displayed again.
          </p>
          <div className="row-inline">
            <code style={{ background: "#0b101b", padding: "6px 10px", borderRadius: 6 }}>
              {oneTimeSecret.rawKey}
            </code>
            <button className="btn btn-primary btn-sm" onClick={() => void copySecret()}>
              {copied ? "Copied" : "Copy Key"}
            </button>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Create Persistent Gateway Key</h3>
        </div>
        <form onSubmit={(e) => void handleCreate(e)}>
          <div className="form-grid">
            <div>
              <label className="field-label">Key Name</label>
              <input
                className="input"
                placeholder="e.g. backend-prod"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
              />
            </div>
            <div>
              <label className="field-label">Expires At (optional local)</label>
              <input
                className="input"
                type="datetime-local"
                value={expiresAt}
                onChange={(e) => setExpiresAt(e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Requests / Min</label>
              <input
                className="input"
                type="number"
                min={1}
                value={rpm}
                onChange={(e) => setRpm(e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Tokens / Min</label>
              <input
                className="input"
                type="number"
                min={1}
                value={tpm}
                onChange={(e) => setTpm(e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Daily Token Limit</label>
              <input
                className="input"
                type="number"
                min={1}
                value={dailyLimit}
                onChange={(e) => setDailyLimit(e.target.value)}
              />
            </div>
            <div>
              <label className="field-label">Monthly Token Limit</label>
              <input
                className="input"
                type="number"
                min={1}
                value={monthlyLimit}
                onChange={(e) => setMonthlyLimit(e.target.value)}
              />
            </div>
          </div>
          <div style={{ marginTop: 12 }}>
            <button className="btn btn-primary" type="submit" disabled={submitting}>
              {submitting ? "Creating..." : "Create API Key"}
            </button>
          </div>
        </form>
      </div>

      {editing && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Edit Key Limits ({editing.id})</h3>
            <button className="btn btn-sm" onClick={() => setEditing(null)}>
              Cancel
            </button>
          </div>
          <form onSubmit={(e) => void handleSaveEdit(e)}>
            <div className="form-grid">
              <div>
                <label className="field-label">Name</label>
                <input
                  className="input"
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                  required
                />
              </div>
              <div>
                <label className="field-label">RPM</label>
                <input
                  className="input"
                  type="number"
                  min={1}
                  value={editRpm}
                  onChange={(e) => setEditRpm(e.target.value)}
                  required
                />
              </div>
              <div>
                <label className="field-label">TPM</label>
                <input
                  className="input"
                  type="number"
                  min={1}
                  value={editTpm}
                  onChange={(e) => setEditTpm(e.target.value)}
                  required
                />
              </div>
              <div>
                <label className="field-label">Daily Tokens</label>
                <input
                  className="input"
                  type="number"
                  min={1}
                  value={editDaily}
                  onChange={(e) => setEditDaily(e.target.value)}
                  required
                />
              </div>
              <div>
                <label className="field-label">Monthly Tokens</label>
                <input
                  className="input"
                  type="number"
                  min={1}
                  value={editMonthly}
                  onChange={(e) => setEditMonthly(e.target.value)}
                  required
                />
              </div>
            </div>
            <div style={{ marginTop: 12 }}>
              <button className="btn btn-primary" type="submit">
                Save Changes
              </button>
            </div>
          </form>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Issued Gateway Keys ({keys.length})</h3>
        </div>
        {loading && keys.length === 0 ? (
          <div className="muted">Loading keys...</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Prefix / ID</th>
                  <th>Status</th>
                  <th>RPM / TPM</th>
                  <th>Daily / Monthly</th>
                  <th>Last Used</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {keys.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="muted">
                      No persistent keys issued yet.
                    </td>
                  </tr>
                ) : (
                  keys.map((k) => {
                    const st = keyStatus(k);
                    const isRevoked = Boolean(k.revoked_at);
                    return (
                      <tr key={k.id}>
                        <td>{k.name}</td>
                        <td>
                          <div className="mono">{k.key_prefix}...</div>
                          <div className="mono muted" style={{ fontSize: 11 }}>
                            {k.id}
                          </div>
                        </td>
                        <td>
                          <span className={`badge ${st.cls}`}>{st.label}</span>
                        </td>
                        <td>
                          {k.requests_per_minute} RPM
                          <div className="muted" style={{ fontSize: 12 }}>
                            {k.tokens_per_minute.toLocaleString()} TPM
                          </div>
                        </td>
                        <td>
                          {k.daily_token_limit.toLocaleString()} /d
                          <div className="muted" style={{ fontSize: 12 }}>
                            {k.monthly_token_limit.toLocaleString()} /mo
                          </div>
                        </td>
                        <td className="mono" style={{ fontSize: 12 }}>
                          {k.last_used_at ? k.last_used_at.slice(0, 19).replace("T", " ") : "Never"}
                        </td>
                        <td>
                          <div className="row-inline">
                            <button className="btn btn-sm" onClick={() => startEdit(k)}>
                              Edit
                            </button>
                            {!isRevoked && (
                              <>
                                <button className="btn btn-sm" onClick={() => void handleRotate(k)}>
                                  Rotate
                                </button>
                                <button
                                  className="btn btn-sm btn-danger"
                                  onClick={() => void handleRevoke(k)}
                                >
                                  Revoke
                                </button>
                              </>
                            )}
                          </div>
                        </td>
                      </tr>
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
