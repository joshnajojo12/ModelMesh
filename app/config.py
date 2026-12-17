"""Application configuration using python-dotenv."""

from dotenv import load_dotenv
import os
import secrets
import hashlib
from typing import Optional, List

# Load environment variables from .env file
load_dotenv()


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