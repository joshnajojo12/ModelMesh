export interface OverviewWindow {
  start: string;
  end: string;
  bucket_minutes: number;
}

export interface OverviewKpis {
  total_requests: number;
  success_count: number;
  failure_count: number;
  success_rate: number;
  cache_hits: number;
  cache_misses: number;
  cache_hit_rate: number;
  reported_tokens: number;
  estimated_tokens: number;
  total_tokens: number;
  total_estimated_cost_usd: number;
  unknown_cost_requests: number;
  avg_latency_ms: number;
  avg_ttft_ms: number | null;
  active_keys_count: number;
  total_keys_count: number;
}

export interface OverviewTimeseriesPoint {
  bucket_start: string;
  requests: number;
  errors: number;
  cache_hits: number;
  tokens: number;
  estimated_cost_usd: number;
  avg_latency_ms: number;
}

export interface ProviderBreakerSummary {
  provider: string;
  state: string;
  failure_count: number;
  failure_threshold: number;
  recovery_timeout_seconds?: number;
  half_open_probes?: number;
}

export interface OverviewProviderItem {
  name: string;
  configured: boolean;
  healthy: boolean;
  circuit_breaker: ProviderBreakerSummary;
}

export interface CacheStats {
  enabled: boolean;
  entries: number;
  max_entries: number;
  ttl_seconds: number;
  allow_non_zero_temp: boolean;
  hits: number;
  misses: number;
  bypasses: number;
  hit_rate: number;
}

export interface RequestLogItem {
  request_id: string;
  key_id: string | null;
  key_prefix: string | null;
  requested_model: string;
  selected_provider: string | null;
  selected_model: string | null;
  routing_strategy: string | null;
  task_category?: string | null;
  task_type?: string | null;
  is_streaming: boolean;
  status_code: number;
  outcome: string;
  latency_ms: number;
  ttft_ms: number | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens: number | null;
  usage_source: string;
  estimated_cost_usd: number | null;
  cost_source: string;
  retry_count: number;
  fallback_used: boolean;
  error_code?: string | null;
  cache_status: string | null;
  routing_reason?: string | null;
  created_at: string;
  attempts?: ProviderAttemptItem[];
}

export interface ProviderAttemptItem {
  attempt_number: number;
  provider: string;
  model: string;
  is_fallback: boolean;
  outcome: string;
  status_code: number | null;
  latency_ms: number;
  error_type: string | null;
  created_at?: string;
}

export interface OverviewResponse {
  window: OverviewWindow;
  kpis: OverviewKpis;
  timeseries: OverviewTimeseriesPoint[];
  recent_requests: RequestLogItem[];
  providers: {
    total: number;
    configured: number;
    healthy: number;
    open_breakers: number;
    half_open_breakers: number;
    items: OverviewProviderItem[];
  };
  cache: CacheStats;
}

export interface APIKeyRecord {
  id: string;
  name: string;
  key_prefix: string;
  created_at: string;
  expires_at: string | null;
  revoked_at: string | null;
  last_used_at: string | null;
  rotated_from_id: string | null;
  requests_per_minute: number;
  tokens_per_minute: number;
  daily_token_limit: number;
  monthly_token_limit: number;
  metadata: Record<string, unknown>;
}

export interface APIKeyCreateResponse {
  api_key: string;
  key: APIKeyRecord;
}

export interface ProviderModelPricing {
  known: boolean;
  input_per_1m: number | null;
  output_per_1m: number | null;
  source?: string;
}

export interface ProviderModelEntry {
  provider: string;
  model: string;
  configured: boolean;
  healthy: boolean;
  circuit_breaker_state: string;
  context_window: number | null;
  supports_streaming: boolean;
  supported_parameters: string[];
  task_suitability: string[];
  pricing: ProviderModelPricing;
}

export interface ProvidersCatalogueResponse {
  providers: Array<{
    name: string;
    configured: boolean;
    healthy: boolean;
    model_count: number;
    circuit_breaker: ProviderBreakerSummary;
  }>;
  models: ProviderModelEntry[];
}

export interface UsageAggregateBucket {
  total_requests: number;
  success_count: number;
  failure_count: number;
  reported_tokens: number;
  estimated_tokens: number;
  total_tokens: number;
  total_estimated_cost_usd: number;
  unknown_cost_requests: number;
  avg_latency_ms: number;
  retry_rate: number;
  fallback_rate: number;
}

export interface UsageSummaryResponse extends UsageAggregateBucket {
  by_provider: Record<string, UsageAggregateBucket>;
  by_model: Record<string, UsageAggregateBucket>;
  by_key: Record<string, UsageAggregateBucket>;
}

export interface QuotaStatus {
  limit: number;
  used: number;
  remaining: number;
}

export interface KeyUsageResponse {
  key: APIKeyRecord;
  analytics: UsageSummaryResponse;
  quotas: {
    requests_per_minute: QuotaStatus;
    tokens_per_minute: QuotaStatus;
    daily_token_limit: QuotaStatus;
    monthly_token_limit: QuotaStatus;
  };
}

export interface RequestLogsResponse {
  object: string;
  total: number;
  limit: number;
  offset: number;
  data: RequestLogItem[];
}

export interface RoutingConfigResponse {
  routing: {
    strategy: string;
    default_provider: string;
    default_model: string;
    provider_priorities: Record<string, number>;
    task_category_mapping: Record<string, string>;
    allow_mock: boolean;
    lookback_hours: number;
    min_samples: number;
    profile_ttl_seconds: number;
    expose_headers: boolean;
  };
  reliability: {
    enabled: boolean;
    max_retry_attempts: number;
    initial_retry_delay_seconds: number;
    max_retry_delay_seconds: number;
    retry_jitter: number;
    request_deadline_seconds: number;
    max_fallback_attempts: number;
    fallback_on_explicit: boolean;
    allow_mock_fallback: boolean;
    circuit_breaker_failure_threshold: number;
    circuit_breaker_recovery_seconds: number;
    circuit_breaker_half_open_probes: number;
  };
  cache: CacheStats;
}

export interface RoutingProfileItem {
  provider: string;
  model: string;
  is_configured: boolean;
  context_window: number | null;
  supports_streaming: boolean;
  supported_parameters: string[];
  task_suitability: string[];
  pricing: ProviderModelPricing;
  circuit_breaker_state: string;
  telemetry: {
    sample_count: number;
    success_rate: number;
    avg_latency_ms: number;
    p95_latency_ms: number;
    avg_ttft_ms: number | null;
    cold_start: boolean;
  };
}

export interface RoutingDecisionPayload {
  selected_provider: string;
  selected_model: string;
  routing_strategy: string;
  strategy?: string;
  task_category?: string | null;
  task_type?: string | null;
  reason?: string;
  fallback_candidates?: string[];
  score_breakdown?: Array<Record<string, unknown>>;
  filtered_out?: Array<Record<string, unknown>>;
}

export interface PlaygroundTelemetry {
  request_id: string;
  provider: string | null;
  model: string | null;
  requested_model: string;
  routing_strategy: string | null;
  routing_decision: RoutingDecisionPayload | null;
  cache_status: string;
  latency_ms: number;
  ttft_ms: number | null;
  usage: {
    prompt_tokens: number | null;
    completion_tokens: number | null;
    total_tokens: number | null;
  };
  usage_source: string;
  estimated_cost_usd: number | null;
  cost_source: string;
  retry_count: number;
  fallback_used: boolean;
  attempts: ProviderAttemptItem[];
}

export interface PlaygroundChatResponse {
  response: {
    id: string;
    model: string;
    choices: Array<{
      index: number;
      message: { role: string; content: string };
      finish_reason: string | null;
    }>;
  };
  telemetry: PlaygroundTelemetry;
}
