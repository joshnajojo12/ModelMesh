"""Application configuration using python-dotenv."""

from dotenv import dotenv_values, load_dotenv
import logging
import os
import re
import secrets
import hashlib
import sys
from typing import Dict, Optional, List


def clean_secret_value(value: Optional[str]) -> str:
    """Strip leading UTF-8 BOM, surrounding whitespace, and CR/LF from credentials."""
    if not value:
        return ""
    return value.lstrip("\ufeff").strip()


def _pre_env_digest(value: Optional[str]) -> Optional[str]:
    cleaned = clean_secret_value(value)
    if not cleaned:
        return None
    return hashlib.sha256(cleaned.encode()).hexdigest()


# Record digests of any pre-existing shell/process admin env vars BEFORE load_dotenv()
# so development startup can warn when a stale shell variable overrides .env.
_PRE_DOTENV_ADMIN_HASHES: Dict[str, Optional[str]] = {
    "ADMIN_API_KEY": _pre_env_digest(os.environ.get("ADMIN_API_KEY")),
    "ADMIN_API_KEY_HASH": _pre_env_digest(os.environ.get("ADMIN_API_KEY_HASH")),
}

# Load environment variables from .env file (UTF-8 with BOM tolerance; real env vars win by default)
load_dotenv(encoding="utf-8-sig")


def _get_env_float(name: str, default: float) -> float:
    """Get environment variable as float with validation."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"Invalid value for {name}: '{value}'. Must be a valid float.")


def _get_env_int(name: str, default: int) -> int:
    """Get environment variable as int with validation."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"Invalid value for {name}: '{value}'. Must be a valid integer.")


def _get_env_str(name: str, default: str) -> str:
    """Get environment variable as string with validation."""
    value = os.getenv(name)
    if value is None:
        return default
    return value


def _get_env_bool(name: str, default: bool) -> bool:
    """Get environment variable as bool with validation."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in ("true", "1", "yes", "on")


def _get_env_list(name: str, default: Optional[List[str]] = None) -> List[str]:
    """Get environment variable as comma-separated list."""
    value = os.getenv(name)
    if value is None:
        return default or []
    return [v.strip() for v in value.split(",") if v.strip()]


# ========================================================================
# Server Configuration
# ========================================================================

HOST = _get_env_str("HOST", "127.0.0.1")
PORT = _get_env_int("PORT", 8080)
LOG_LEVEL = _get_env_str("LOG_LEVEL", "INFO").upper()

# ========================================================================
# Provider Configuration
# ========================================================================

DEFAULT_PROVIDER = _get_env_str("DEFAULT_PROVIDER", "mock")

_raw_latency = _get_env_float("MOCK_LATENCY_SECONDS", 0.05)
if _raw_latency < 0:
    raise ValueError("MOCK_LATENCY_SECONDS must be non-negative")
MOCK_LATENCY_SECONDS = _raw_latency

_raw_error_rate = _get_env_float("MOCK_ERROR_RATE", 0.0)
if not 0.0 <= _raw_error_rate <= 1.0:
    raise ValueError("MOCK_ERROR_RATE must be between 0.0 and 1.0")
MOCK_ERROR_RATE = _raw_error_rate

# ========================================================================
# Gemini Provider Configuration
# ========================================================================

GEMINI_API_KEY = _get_env_str("GEMINI_API_KEY", "")
GEMINI_DEFAULT_MODEL = _get_env_str("GEMINI_DEFAULT_MODEL", "gemini-1.5-flash")
GEMINI_TIMEOUT_SECONDS = _get_env_float("GEMINI_TIMEOUT_SECONDS", 30.0)

# Validate Gemini timeout
if GEMINI_TIMEOUT_SECONDS <= 0:
    raise ValueError("GEMINI_TIMEOUT_SECONDS must be positive")

# Validate model is not empty
if not GEMINI_DEFAULT_MODEL:
    raise ValueError("GEMINI_DEFAULT_MODEL must not be empty")

# ========================================================================
# OpenRouter Provider Configuration (P5)
# ========================================================================

OPENROUTER_API_KEY = _get_env_str("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = _get_env_str("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_DEFAULT_MODEL = _get_env_str("OPENROUTER_DEFAULT_MODEL", "openrouter:auto")
OPENROUTER_TIMEOUT_SECONDS = _get_env_float("OPENROUTER_TIMEOUT_SECONDS", 30.0)
OPENROUTER_CATALOG_CACHE_TTL_SECONDS = _get_env_float("OPENROUTER_CATALOG_CACHE_TTL_SECONDS", 3600.0)

# Validate OpenRouter timeout
if OPENROUTER_TIMEOUT_SECONDS <= 0:
    raise ValueError("OPENROUTER_TIMEOUT_SECONDS must be positive")

# Validate catalogue cache TTL
if OPENROUTER_CATALOG_CACHE_TTL_SECONDS <= 0:
    raise ValueError("OPENROUTER_CATALOG_CACHE_TTL_SECONDS must be positive")

# ========================================================================
# Routing Configuration (P6)
# ========================================================================

# Routing strategy: default | priority | capability | task_aware
ROUTING_STRATEGY = _get_env_str("ROUTING_STRATEGY", "task_aware")

# Default provider for auto routing (used as fallback)
ROUTING_DEFAULT_PROVIDER = _get_env_str("ROUTING_DEFAULT_PROVIDER", "mock")

# Provider priorities (comma-separated key=value pairs, lower = higher priority)
# Example: "openrouter=10,gemini=20,mock=100"
ROUTING_PROVIDER_PRIORITIES = _get_env_str("ROUTING_PROVIDER_PRIORITIES", "")

# Task category to provider mapping (comma-separated key=value pairs)
# Example: "coding=openrouter,reasoning=openrouter,summarization=gemini,general_chat=mock"
ROUTING_TASK_MAPPING = _get_env_str("ROUTING_TASK_MAPPING", "")

# ========================================================================
# Reliability Configuration (P7)
# ========================================================================

# Enable/disable reliability features (retries, circuit breakers, fallback)
RELIABILITY_ENABLED = _get_env_bool("RELIABILITY_ENABLED", True)

# Maximum retry attempts per provider (including initial attempt)
MAX_RETRY_ATTEMPTS = _get_env_int("MAX_RETRY_ATTEMPTS", 3)

# Initial retry delay in seconds
INITIAL_RETRY_DELAY_SECONDS = _get_env_float("INITIAL_RETRY_DELAY_SECONDS", 0.5)

# Maximum retry delay in seconds
MAX_RETRY_DELAY_SECONDS = _get_env_float("MAX_RETRY_DELAY_SECONDS", 10.0)

# Jitter factor (0.0 to 1.0) - adds randomness to retry delays
RETRY_JITTER = _get_env_float("RETRY_JITTER", 0.2)

# Circuit breaker failure threshold (consecutive failures before opening)
CIRCUIT_BREAKER_FAILURE_THRESHOLD = _get_env_int("CIRCUIT_BREAKER_FAILURE_THRESHOLD", 5)

# Circuit breaker recovery timeout in seconds (time before half-open)
CIRCUIT_BREAKER_RECOVERY_SECONDS = _get_env_float("CIRCUIT_BREAKER_RECOVERY_SECONDS", 30.0)

# Number of successful probes needed in half-open state to close
CIRCUIT_BREAKER_HALF_OPEN_PROBES = _get_env_int("CIRCUIT_BREAKER_HALF_OPEN_PROBES", 3)

# Maximum fallback attempts (0 = no fallback)
MAX_FALLBACK_ATTEMPTS = _get_env_int("MAX_FALLBACK_ATTEMPTS", 3)

# Enable fallback for explicit model selections (not just "auto")
FALLBACK_ON_EXPLICIT = _get_env_bool("FALLBACK_ON_EXPLICIT", False)

# Overall request deadline in seconds (includes retries, fallback, etc.)
REQUEST_DEADLINE_SECONDS = _get_env_float("REQUEST_DEADLINE_SECONDS", 60.0)

# ========================================================================
# Gateway Authentication Configuration
# ========================================================================

# Whether to require authentication for protected endpoints
REQUIRE_AUTH = _get_env_bool("REQUIRE_AUTH", False)

# ModelMesh virtual API key(s) - comma-separated list of raw keys
# In development, you can set MODELMESH_API_KEYS to a known value for testing
# In production, use a secure key generation and store only hashes
RAW_API_KEYS = _get_env_list("MODELMESH_API_KEYS")

# Optional: Path to a file containing one key per line (for production)
API_KEYS_FILE = _get_env_str("API_KEYS_FILE", "")

# Hash algorithm for storing keys (sha256 is secure and fast)
KEY_HASH_ALGORITHM = _get_env_str("KEY_HASH_ALGORITHM", "sha256")

# Prefix for ModelMesh API keys (for identification)
API_KEY_PREFIX = _get_env_str("API_KEY_PREFIX", "mm-")


def _hash_key(key: str) -> str:
    """Hash an API key using the configured algorithm."""
    if KEY_HASH_ALGORITHM == "sha256":
        return hashlib.sha256(key.encode()).hexdigest()
    else:
        # Fallback to sha256
        return hashlib.sha256(key.encode()).hexdigest()


def _verify_key(provided_key: str, stored_hash: str) -> bool:
    """Verify a provided key against a stored hash using constant-time comparison."""
    provided_hash = _hash_key(provided_key)
    return secrets.compare_digest(provided_hash, stored_hash)


def _generate_api_key() -> str:
    """Generate a new cryptographically secure API key."""
    # Format: mm-<32 random bytes as hex>
    random_part = secrets.token_hex(32)
    return f"{API_KEY_PREFIX}{random_part}"


# Initialize key hashes from environment
# In development, we can accept raw keys from env for simplicity
# In production, only hashes should be stored
def _load_api_keys() -> set[str]:
    """Load API key hashes from configured sources."""
    hashes = set()

    # Load from environment variable (for development)
    for raw_key in RAW_API_KEYS:
        if raw_key:
            hashes.add(_hash_key(raw_key))

    # Load from file (for production)
    if API_KEYS_FILE:
        try:
            with open(API_KEYS_FILE, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        # Assume file contains pre-hashed keys
                        hashes.add(line)
        except FileNotFoundError:
            pass  # File is optional

    return hashes


# Computed at startup
API_KEY_HASHES = _load_api_keys()

# Development mode: if dev mode is enabled and no keys configured,
# we'll auto-generate a dev key for convenience
DEV_MODE = _get_env_bool("DEV_MODE", True)
DEV_API_KEY: Optional[str] = None

if DEV_MODE and not API_KEY_HASHES:
    # Generate a dev key for easy local testing
    DEV_API_KEY = _generate_api_key()
    API_KEY_HASHES.add(_hash_key(DEV_API_KEY))

# ========================================================================
# Persistent API Management & Traffic Control Configuration (P8)
# ========================================================================

DATABASE_PATH = _get_env_str("DATABASE_PATH", "data/modelmesh.db")
DB_BUSY_TIMEOUT_MS = _get_env_int("DB_BUSY_TIMEOUT_MS", 5000)
if DB_BUSY_TIMEOUT_MS <= 0:
    raise ValueError("DB_BUSY_TIMEOUT_MS must be positive")

# Separate administrative credential (fail-closed if empty; never auto-generated)
# Precedence: real shell env vars > .env; and non-empty ADMIN_API_KEY_HASH > ADMIN_API_KEY.
# Empty or whitespace/BOM-only values are treated as unset.
ADMIN_API_KEY = clean_secret_value(_get_env_str("ADMIN_API_KEY", ""))
_RAW_ADMIN_KEY_HASH = clean_secret_value(_get_env_str("ADMIN_API_KEY_HASH", ""))
if _RAW_ADMIN_KEY_HASH:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", _RAW_ADMIN_KEY_HASH):
        raise ValueError("ADMIN_API_KEY_HASH must be a valid 64-character SHA-256 hex digest")
    ADMIN_API_KEY_HASH: Optional[str] = _RAW_ADMIN_KEY_HASH.lower()
elif ADMIN_API_KEY:
    ADMIN_API_KEY_HASH = _hash_key(ADMIN_API_KEY)
else:
    ADMIN_API_KEY_HASH = None

# Safe non-unlimited defaults for persistent gateway API keys
DEFAULT_KEY_REQUESTS_PER_MINUTE = _get_env_int("DEFAULT_KEY_REQUESTS_PER_MINUTE", 60)
DEFAULT_KEY_TOKENS_PER_MINUTE = _get_env_int("DEFAULT_KEY_TOKENS_PER_MINUTE", 60000)
DEFAULT_KEY_DAILY_TOKEN_LIMIT = _get_env_int("DEFAULT_KEY_DAILY_TOKEN_LIMIT", 500000)
DEFAULT_KEY_MONTHLY_TOKEN_LIMIT = _get_env_int("DEFAULT_KEY_MONTHLY_TOKEN_LIMIT", 5000000)
DEFAULT_RESERVED_COMPLETION_TOKENS = _get_env_int("DEFAULT_RESERVED_COMPLETION_TOKENS", 512)

for _limit_name, _limit_val in (
    ("DEFAULT_KEY_REQUESTS_PER_MINUTE", DEFAULT_KEY_REQUESTS_PER_MINUTE),
    ("DEFAULT_KEY_TOKENS_PER_MINUTE", DEFAULT_KEY_TOKENS_PER_MINUTE),
    ("DEFAULT_KEY_DAILY_TOKEN_LIMIT", DEFAULT_KEY_DAILY_TOKEN_LIMIT),
    ("DEFAULT_KEY_MONTHLY_TOKEN_LIMIT", DEFAULT_KEY_MONTHLY_TOKEN_LIMIT),
    ("DEFAULT_RESERVED_COMPLETION_TOKENS", DEFAULT_RESERVED_COMPLETION_TOKENS),
):
    if _limit_val < 1:
        raise ValueError(f"{_limit_name} must be at least 1")

# ========================================================================
# Usage, Cost Tracking & Observability Configuration (P9)
# ========================================================================

# Logging format: json | text
LOG_FORMAT = _get_env_str("LOG_FORMAT", "json").lower()
if LOG_FORMAT not in ("json", "text"):
    raise ValueError("LOG_FORMAT must be 'json' or 'text'")

# Optional model pricing overrides (JSON string or path to JSON file)
MODEL_PRICING_JSON = _get_env_str("MODEL_PRICING_JSON", "")
MODEL_PRICING_FILE = _get_env_str("MODEL_PRICING_FILE", "")

# Prometheus /metrics endpoint policy (true = public/scrapeable, false = requires ADMIN_API_KEY)
METRICS_PUBLIC = _get_env_bool("METRICS_PUBLIC", True)

# ========================================================================
# Intelligent Routing & Exact-Cache Configuration (P10)
# ========================================================================

# Allow automatic routing to MockProvider when no real provider is configured
ROUTING_ALLOW_MOCK = _get_env_bool("ROUTING_ALLOW_MOCK", DEV_MODE)

# Historical telemetry profiling window & smoothing for routing decisions
ROUTING_LOOKBACK_HOURS = _get_env_int("ROUTING_LOOKBACK_HOURS", 24)
ROUTING_PROFILE_TTL_SECONDS = _get_env_float("ROUTING_PROFILE_TTL_SECONDS", 15.0)
ROUTING_MIN_SAMPLES = _get_env_int("ROUTING_MIN_SAMPLES", 5)

if ROUTING_LOOKBACK_HOURS < 1:
    raise ValueError("ROUTING_LOOKBACK_HOURS must be at least 1")
if ROUTING_PROFILE_TTL_SECONDS < 0:
    raise ValueError("ROUTING_PROFILE_TTL_SECONDS must be non-negative")
if ROUTING_MIN_SAMPLES < 1:
    raise ValueError("ROUTING_MIN_SAMPLES must be at least 1")

# Exact-response cache (single-node bounded LRU + TTL; opt-in via CACHE_ENABLED=true)
CACHE_ENABLED = _get_env_bool("CACHE_ENABLED", False)
CACHE_TTL_SECONDS = _get_env_float("CACHE_TTL_SECONDS", 300.0)
CACHE_MAX_ENTRIES = _get_env_int("CACHE_MAX_ENTRIES", 512)
CACHE_ALLOW_NON_ZERO_TEMP = _get_env_bool("CACHE_ALLOW_NON_ZERO_TEMP", False)

if CACHE_TTL_SECONDS <= 0:
    raise ValueError("CACHE_TTL_SECONDS must be positive")
if CACHE_MAX_ENTRIES < 1:
    raise ValueError("CACHE_MAX_ENTRIES must be at least 1")

# Diagnostic routing/cache response headers on /v1/chat/completions
EXPOSE_ROUTING_HEADERS = _get_env_bool("EXPOSE_ROUTING_HEADERS", True)

# Developer dashboard UI served at /dashboard (static SPA only; API data remains behind ADMIN_API_KEY)
DASHBOARD_ENABLED = _get_env_bool("DASHBOARD_ENABLED", True)

# Allow skipping dashboard/admin login ONLY when APP_ENV=development and safely bound to localhost
DASHBOARD_LOCAL_NO_AUTH = _get_env_bool("DASHBOARD_LOCAL_NO_AUTH", True)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "::ffff:127.0.0.1"}


def is_loopback_host(host_value: Optional[str]) -> bool:
    """Return True only when host_value (optionally with :port) resolves strictly to loopback."""
    if not host_value:
        return False
    raw = host_value.strip().lower()
    if not raw:
        return False
    if raw.startswith("["):
        end_bracket = raw.find("]")
        if end_bracket == -1:
            return False
        hostname = raw[1:end_bracket]
    elif raw.count(":") == 1:
        hostname = raw.split(":", 1)[0]
    else:
        hostname = raw
    return hostname in _LOOPBACK_HOSTS


def is_local_dashboard_auth_config_eligible() -> bool:
    """Return True only if server environment and bind host allow local-only dashboard bypass."""
    env_mode = str(globals().get("APP_ENV", "development")).strip().lower()
    allow_flag = bool(globals().get("DASHBOARD_LOCAL_NO_AUTH", True))
    bind_host = globals().get("HOST", "")
    return env_mode == "development" and allow_flag and is_loopback_host(bind_host)

# ========================================================================
# Production Hardening, Limits & Environment Mode (P12)
# ========================================================================

APP_ENV = _get_env_str("APP_ENV", "development").strip().lower()
if APP_ENV not in ("development", "staging", "production"):
    raise ValueError("APP_ENV must be 'development', 'staging', or 'production'")

ALLOWED_ORIGINS = _get_env_list("ALLOWED_ORIGINS", [])
ALLOW_INSECURE_CORS_WILDCARD = _get_env_bool("ALLOW_INSECURE_CORS_WILDCARD", False)

MAX_REQUEST_BODY_BYTES = _get_env_int("MAX_REQUEST_BODY_BYTES", 1_048_576)
if MAX_REQUEST_BODY_BYTES < 1024:
    raise ValueError("MAX_REQUEST_BODY_BYTES must be at least 1024")

MAX_CONCURRENT_REQUESTS = _get_env_int("MAX_CONCURRENT_REQUESTS", 100)
if MAX_CONCURRENT_REQUESTS < 1:
    raise ValueError("MAX_CONCURRENT_REQUESTS must be at least 1")

PRODUCTION_ALLOW_MOCK = _get_env_bool("PRODUCTION_ALLOW_MOCK", False)

_WEAK_ADMIN_SECRETS = {
    "change-me",
    "changeme",
    "secret",
    "admin",
    "password",
    "test",
    "default",
    "replace-me",
    "your-admin-secret",
    "your-separate-admin-secret",
}


def validate_production_config() -> None:
    """Fail fast when insecure development defaults are active in APP_ENV=production."""
    if APP_ENV != "production":
        return

    errors: List[str] = []
    if DEV_MODE:
        errors.append("DEV_MODE must be false when APP_ENV=production")
    if not REQUIRE_AUTH:
        errors.append("REQUIRE_AUTH must be true when APP_ENV=production")

    auth_mod = sys.modules.get("app.auth")
    effective_admin_hash = ADMIN_API_KEY_HASH or (
        getattr(auth_mod, "ADMIN_API_KEY_HASH", None) if auth_mod is not None else None
    )
    if not effective_admin_hash:
        errors.append("ADMIN_API_KEY or ADMIN_API_KEY_HASH must be configured when APP_ENV=production")

    if ADMIN_API_KEY:
        stripped = ADMIN_API_KEY.strip()
        if len(stripped) < 16 or stripped.lower() in _WEAK_ADMIN_SECRETS:
            errors.append(
                "ADMIN_API_KEY is too weak for production (require >= 16 non-placeholder characters)"
            )

    rel_mod = sys.modules.get("app.reliability.config")
    if rel_mod is not None:
        allow_mock_fallback = bool(getattr(rel_mod, "ALLOW_MOCK_FALLBACK", False))
    else:
        allow_mock_fallback = _get_env_bool("ALLOW_MOCK_FALLBACK", False)

    if allow_mock_fallback:
        errors.append("ALLOW_MOCK_FALLBACK must be false when APP_ENV=production")

    if ROUTING_ALLOW_MOCK and not PRODUCTION_ALLOW_MOCK:
        errors.append(
            "ROUTING_ALLOW_MOCK must be false when APP_ENV=production "
            "(set PRODUCTION_ALLOW_MOCK=true only to explicitly override)"
        )

    if "*" in ALLOWED_ORIGINS and not ALLOW_INSECURE_CORS_WILDCARD:
        errors.append(
            "Wildcard '*' in ALLOWED_ORIGINS is disallowed in production "
            "(set explicit origins or ALLOW_INSECURE_CORS_WILDCARD=true)"
        )

    if errors:
        raise ValueError("Production configuration validation failed: " + "; ".join(errors))


def get_admin_auth_mode() -> str:
    """Return effective admin auth mode ('hash', 'key', or 'none') without exposing secrets."""
    raw_hash = clean_secret_value(globals().get("_RAW_ADMIN_KEY_HASH", ""))
    cleaned_key = clean_secret_value(ADMIN_API_KEY)
    auth_mod = sys.modules.get("app.auth")
    auth_override = clean_secret_value(getattr(auth_mod, "ADMIN_API_KEY_HASH", None)) if auth_mod else ""
    effective_hash = auth_override or clean_secret_value(ADMIN_API_KEY_HASH)

    if raw_hash or (effective_hash and not cleaned_key):
        return "hash"
    if cleaned_key or effective_hash:
        return "key"
    return "none"


def log_admin_auth_startup_diagnostics(
    startup_logger: Optional[logging.Logger] = None,
    env_file: str = ".env",
    pre_env_hashes: Optional[Dict[str, Optional[str]]] = None,
) -> str:
    """
    Log non-secret admin auth mode and warn in development when shell env vars override .env.
    """
    target_logger = startup_logger or logging.getLogger("app.config")

    if APP_ENV == "development":
        pre_hashes = pre_env_hashes if pre_env_hashes is not None else _PRE_DOTENV_ADMIN_HASHES
        dotenv_map = dotenv_values(env_file, encoding="utf-8-sig") if os.path.isfile(env_file) else {}
        for var in ("ADMIN_API_KEY", "ADMIN_API_KEY_HASH"):
            pre_hash = pre_hashes.get(var)
            if pre_hash is None:
                continue
            env_hash = _pre_env_digest(dotenv_map.get(var))
            if pre_hash != env_hash:
                target_logger.warning(
                    "Environment variable %s from the shell/process environment differs from %s "
                    "and overrides it; clear %s in your shell if you want %s to apply.",
                    var,
                    env_file,
                    var,
                    env_file,
                )

    mode = get_admin_auth_mode()
    if mode == "hash":
        target_logger.info("admin auth: hash configured")
    elif mode == "key":
        target_logger.info("admin auth: key configured")
    else:
        target_logger.info("admin auth: NOT configured (admin API returns 503)")

    if is_local_dashboard_auth_config_eligible():
        target_logger.info(
            "dashboard local dev auth bypass: enabled for unproxied localhost requests (APP_ENV=development)"
        )
    return mode


if APP_ENV == "production":
    validate_production_config()