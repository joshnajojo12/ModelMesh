import { useCallback, useEffect, useState } from "react";
import { AdminApiError, adminApi } from "./api";
import { ApiKeysSection } from "./components/ApiKeysSection";
import { OverviewSection } from "./components/OverviewSection";
import { PlaygroundSection } from "./components/PlaygroundSection";
import { ProvidersSection } from "./components/ProvidersSection";
import { RequestLogsSection } from "./components/RequestLogsSection";
import { RoutingSection } from "./components/RoutingSection";
import { UsageSection } from "./components/UsageSection";

type SectionId =
  | "overview"
  | "keys"
  | "providers"
  | "usage"
  | "requests"
  | "routing"
  | "playground";

const SECTIONS: Array<{ id: SectionId; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "keys", label: "API Keys" },
  { id: "providers", label: "Providers & Models" },
  { id: "usage", label: "Usage & Cost" },
  { id: "requests", label: "Request Logs" },
  { id: "routing", label: "Routing & Reliability" },
  { id: "playground", label: "Playground" },
];

const SESSION_TOKEN_KEY = "modelmesh_admin_token";

export function App() {
  const [token, setToken] = useState<string>(
    () => window.sessionStorage.getItem(SESSION_TOKEN_KEY) ?? "",
  );
  const [authChecked, setAuthChecked] = useState(false);
  const [localDevNoAuth, setLocalDevNoAuth] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [authConfigWarning, setAuthConfigWarning] = useState(false);
  const [checkingAuth, setCheckingAuth] = useState(false);

  const [activeSection, setActiveSection] = useState<SectionId>("overview");
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    adminApi
      .getDashboardAuthStatus()
      .then((status) => {
        if (cancelled) return;
        if (status.local_dev_no_auth) {
          window.sessionStorage.removeItem(SESSION_TOKEN_KEY);
          setToken("");
          setLocalDevNoAuth(true);
        } else {
          setLocalDevNoAuth(false);
        }
      })
      .catch(() => {
        if (!cancelled) setLocalDevNoAuth(false);
      })
      .finally(() => {
        if (!cancelled) setAuthChecked(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleLock = useCallback(() => {
    window.sessionStorage.removeItem(SESSION_TOKEN_KEY);
    setToken("");
    setTokenInput("");
  }, []);

  const handleAuthError = useCallback(
    (err: unknown) => {
      if (err instanceof AdminApiError) {
        if (err.status === 401) {
          setLocalDevNoAuth(false);
          setAuthError("Admin key rejected (401). Please sign in again.");
          setAuthConfigWarning(false);
          handleLock();
        } else if (err.status === 503) {
          setLocalDevNoAuth(false);
          setAuthError(
            "Server admin authentication is not configured (503). Set ADMIN_API_KEY or ADMIN_API_KEY_HASH on the gateway and restart.",
          );
          setAuthConfigWarning(true);
          handleLock();
        }
      }
    },
    [handleLock],
  );

  async function handleSignIn(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = tokenInput.trim();
    if (!trimmed) return;
    setCheckingAuth(true);
    setAuthError(null);
    setAuthConfigWarning(false);
    try {
      await adminApi.getOverview(trimmed, 24);
      window.sessionStorage.setItem(SESSION_TOKEN_KEY, trimmed);
      setToken(trimmed);
      setTokenInput("");
    } catch (err) {
      if (err instanceof AdminApiError && err.status === 503) {
        setAuthConfigWarning(true);
        setAuthError(
          "Administrative authentication is disabled/unconfigured on the backend (HTTP 503). Configure ADMIN_API_KEY in .env before signing in.",
        );
      } else if (err instanceof AdminApiError && err.status === 401) {
        setAuthError("Invalid ADMIN_API_KEY (HTTP 401). Verify your admin token and try again.");
      } else {
        setAuthError(err instanceof Error ? err.message : "Failed to verify admin token");
      }
    } finally {
      setCheckingAuth(false);
    }
  }

  if (!authChecked) {
    return (
      <div className="auth-gate">
        <div className="auth-card">
          <div className="brand-title">ModelMesh Control Plane</div>
          <div className="muted">Checking dashboard access...</div>
        </div>
      </div>
    );
  }

  if (!localDevNoAuth && !token) {
    return (
      <div className="auth-gate">
        <div className="auth-card">
          <div>
            <div className="brand-title">ModelMesh Control Plane</div>
            <div className="brand-sub">Self-hosted Developer Dashboard & Playground</div>
          </div>

          <p className="muted" style={{ margin: 0, fontSize: 13 }}>
            Enter your server <code>ADMIN_API_KEY</code> to unlock <code>/admin/v1/*</code> APIs.
            Credentials stay only in browser <code>sessionStorage</code> and are never embedded in
            static assets.
          </p>

          {authError && (
            <div className={`alert ${authConfigWarning ? "alert-warn" : "alert-error"}`}>
              {authError}
            </div>
          )}

          <form onSubmit={(e) => void handleSignIn(e)} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div>
              <label className="field-label">Admin API Key</label>
              <input
                className="input"
                type="password"
                autoComplete="off"
                placeholder="Enter ADMIN_API_KEY..."
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                required
              />
            </div>
            <button className="btn btn-primary" type="submit" disabled={checkingAuth}>
              {checkingAuth ? "Verifying..." : "Sign In"}
            </button>
          </form>
        </div>
      </div>
    );
  }

  const currentLabel = SECTIONS.find((s) => s.id === activeSection)?.label ?? "Dashboard";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-title">ModelMesh</div>
          <div className="brand-sub">Gateway Control Plane</div>
        </div>

        <nav className="nav-list" aria-label="Dashboard sections">
          {SECTIONS.map((sec) => (
            <button
              key={sec.id}
              className={`nav-btn ${activeSection === sec.id ? "active" : ""}`}
              onClick={() => setActiveSection(sec.id)}
            >
              <span>{sec.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="muted" style={{ fontSize: 11.5 }}>
            {localDevNoAuth
              ? "Local dev mode (no login)"
              : "Admin session active (sessionStorage)"}
          </div>
          {!localDevNoAuth && (
            <button className="btn btn-sm" onClick={handleLock}>
              Lock / Sign Out
            </button>
          )}
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <h1 className="topbar-title">{currentLabel}</h1>
          <div className="topbar-actions">
            <a className="btn btn-sm" href="/docs" target="_blank" rel="noreferrer" style={{ textDecoration: "none" }}>
              OpenAPI
            </a>
            <a className="btn btn-sm" href="/metrics" target="_blank" rel="noreferrer" style={{ textDecoration: "none" }}>
              Metrics
            </a>
            <button
              className="btn btn-primary btn-sm"
              onClick={() => setRefreshTick((t) => t + 1)}
            >
              Refresh
            </button>
          </div>
        </header>

        <main className="content">
          {activeSection === "overview" && (
            <OverviewSection
              token={token}
              refreshTick={refreshTick}
              onAuthError={handleAuthError}
            />
          )}
          {activeSection === "keys" && (
            <ApiKeysSection
              token={token}
              refreshTick={refreshTick}
              onAuthError={handleAuthError}
            />
          )}
          {activeSection === "providers" && (
            <ProvidersSection
              token={token}
              refreshTick={refreshTick}
              onAuthError={handleAuthError}
            />
          )}
          {activeSection === "usage" && (
            <UsageSection
              token={token}
              refreshTick={refreshTick}
              onAuthError={handleAuthError}
            />
          )}
          {activeSection === "requests" && (
            <RequestLogsSection
              token={token}
              refreshTick={refreshTick}
              onAuthError={handleAuthError}
            />
          )}
          {activeSection === "routing" && (
            <RoutingSection
              token={token}
              refreshTick={refreshTick}
              onAuthError={handleAuthError}
            />
          )}
          {activeSection === "playground" && (
            <PlaygroundSection token={token} onAuthError={handleAuthError} />
          )}
        </main>
      </div>
    </div>
  );
}
