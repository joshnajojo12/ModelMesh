import type {
  APIKeyCreateResponse,
  APIKeyRecord,
  CacheStats,
  KeyUsageResponse,
  OverviewResponse,
  PlaygroundChatResponse,
  PlaygroundTelemetry,
  ProvidersCatalogueResponse,
  RequestLogsResponse,
  RoutingConfigResponse,
  RoutingDecisionPayload,
  RoutingProfileItem,
  UsageSummaryResponse,
} from "./types";

export class AdminApiError extends Error {
  status: number;
  code: string | null;

  constructor(status: number, message: string, code: string | null = null) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function requestJson<T>(
  token: string,
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  if (token.trim()) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(path, { ...init, headers });
  const text = await res.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }

  if (!res.ok) {
    const errObj =
      parsed && typeof parsed === "object" && "error" in parsed
        ? (parsed as { error?: { message?: string; code?: string; type?: string } }).error
        : null;
    const msg =
      errObj?.message ||
      (parsed && typeof parsed === "object" && "detail" in parsed
        ? String((parsed as { detail: unknown }).detail)
        : `HTTP ${res.status}`);
    throw new AdminApiError(res.status, msg, errObj?.code || errObj?.type || null);
  }

  return parsed as T;
}

export const adminApi = {
  async getDashboardAuthStatus(): Promise<{ local_dev_no_auth: boolean; environment: string }> {
    const res = await fetch("/dashboard/auth-status", { cache: "no-store" });
    if (!res.ok) {
      return { local_dev_no_auth: false, environment: "unknown" };
    }
    return (await res.json()) as { local_dev_no_auth: boolean; environment: string };
  },

  getOverview(token: string, hours = 24) {
    return requestJson<OverviewResponse>(token, `/admin/v1/overview?hours=${hours}`);
  },

  listKeys(token: string, includeRevoked = true) {
    return requestJson<{ object: string; data: APIKeyRecord[] }>(
      token,
      `/admin/v1/api-keys?include_revoked=${includeRevoked ? "true" : "false"}`,
    );
  },

  createKey(
    token: string,
    body: {
      name: string;
      expires_at?: string | null;
      requests_per_minute?: number;
      tokens_per_minute?: number;
      daily_token_limit?: number;
      monthly_token_limit?: number;
    },
  ) {
    return requestJson<APIKeyCreateResponse>(token, "/admin/v1/api-keys", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  updateKey(
    token: string,
    keyId: string,
    body: {
      name?: string;
      requests_per_minute?: number;
      tokens_per_minute?: number;
      daily_token_limit?: number;
      monthly_token_limit?: number;
    },
  ) {
    return requestJson<{ key: APIKeyRecord }>(token, `/admin/v1/api-keys/${encodeURIComponent(keyId)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    });
  },

  revokeKey(token: string, keyId: string) {
    return requestJson<{ key: APIKeyRecord }>(
      token,
      `/admin/v1/api-keys/${encodeURIComponent(keyId)}/revoke`,
      { method: "POST" },
    );
  },

  rotateKey(token: string, keyId: string) {
    return requestJson<{ api_key: string; key: APIKeyRecord; revoked_key_id: string }>(
      token,
      `/admin/v1/api-keys/${encodeURIComponent(keyId)}/rotate`,
      { method: "POST" },
    );
  },

  getProviders(token: string) {
    return requestJson<ProvidersCatalogueResponse>(token, "/admin/v1/providers");
  },

  getUsageSummary(token: string, params: { start?: string; end?: string } = {}) {
    const qs = new URLSearchParams();
    if (params.start) qs.set("start", params.start);
    if (params.end) qs.set("end", params.end);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<UsageSummaryResponse>(token, `/admin/v1/usage/summary${suffix}`);
  },

  getKeyUsage(token: string, keyId: string) {
    return requestJson<KeyUsageResponse>(token, `/admin/v1/usage/keys/${encodeURIComponent(keyId)}`);
  },

  listRequests(
    token: string,
    params: {
      limit?: number;
      offset?: number;
      key_id?: string;
      provider?: string;
      model?: string;
      outcome?: string;
      include_attempts?: boolean;
    },
  ) {
    const qs = new URLSearchParams();
    if (params.limit !== undefined) qs.set("limit", String(params.limit));
    if (params.offset !== undefined) qs.set("offset", String(params.offset));
    if (params.key_id) qs.set("key_id", params.key_id);
    if (params.provider) qs.set("provider", params.provider);
    if (params.model) qs.set("model", params.model);
    if (params.outcome) qs.set("outcome", params.outcome);
    qs.set("include_attempts", params.include_attempts === false ? "false" : "true");
    return requestJson<RequestLogsResponse>(token, `/admin/v1/requests?${qs.toString()}`);
  },

  getRoutingConfig(token: string) {
    return requestJson<RoutingConfigResponse>(token, "/admin/v1/routing/config");
  },

  getRoutingProfiles(token: string) {
    return requestJson<{ object: string; data: RoutingProfileItem[] }>(
      token,
      "/admin/v1/routing/profiles",
    );
  },

  explainRouting(
    token: string,
    body: {
      model: string;
      messages: Array<{ role: string; content: string }>;
      stream: boolean;
      max_tokens?: number;
    },
  ) {
    return requestJson<RoutingDecisionPayload>(token, "/admin/v1/routing/explain", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  getCacheStats(token: string) {
    return requestJson<CacheStats>(token, "/admin/v1/cache/stats");
  },

  invalidateCache(token: string, body: { key_id?: string | null; model?: string | null }) {
    return requestJson<{ removed: number }>(token, "/admin/v1/cache/invalidate", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  playgroundChat(
    token: string,
    body: {
      model: string;
      messages: Array<{ role: string; content: string }>;
      stream: false;
      temperature?: number;
      max_tokens?: number;
      bypass_cache?: boolean;
      key_id?: string | null;
    },
  ) {
    return requestJson<PlaygroundChatResponse>(token, "/admin/v1/playground/chat", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  async playgroundStream(
    token: string,
    body: {
      model: string;
      messages: Array<{ role: string; content: string }>;
      stream: true;
      temperature?: number;
      max_tokens?: number;
      bypass_cache?: boolean;
      key_id?: string | null;
    },
    handlers: {
      onDelta: (text: string) => void;
      onTelemetry: (telemetry: PlaygroundTelemetry) => void;
      signal?: AbortSignal;
    },
  ) {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (token.trim()) {
      headers.Authorization = `Bearer ${token}`;
    }
    const res = await fetch("/admin/v1/playground/chat", {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: handlers.signal,
    });

    if (!res.ok) {
      const txt = await res.text();
      let msg = `HTTP ${res.status}`;
      try {
        const parsed = JSON.parse(txt);
        msg = parsed?.error?.message || parsed?.detail || msg;
      } catch {
        if (txt) msg = txt;
      }
      throw new AdminApiError(res.status, msg);
    }

    if (!res.body) {
      throw new AdminApiError(500, "Streaming response body missing");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "message";

    const processEventBlock = (block: string) => {
      const lines = block.split(/\r?\n/);
      let evtName = "message";
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event:")) {
          evtName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      currentEvent = evtName;
      const payload = dataLines.join("\n");
      if (!payload || payload === "[DONE]") {
        return;
      }
      const parsed = JSON.parse(payload);
      if (currentEvent === "telemetry") {
        handlers.onTelemetry(parsed as PlaygroundTelemetry);
      } else if (parsed?.error?.message) {
        throw new AdminApiError(502, String(parsed.error.message));
      } else if (Array.isArray(parsed?.choices)) {
        for (const ch of parsed.choices) {
          const piece = ch?.delta?.content;
          if (typeof piece === "string" && piece.length > 0) {
            handlers.onDelta(piece);
          }
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx = buffer.indexOf("\n\n");
      while (idx !== -1) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        if (block.trim()) {
          processEventBlock(block);
        }
        idx = buffer.indexOf("\n\n");
      }
    }
    if (buffer.trim()) {
      processEventBlock(buffer);
    }
  },
};
