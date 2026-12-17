"""Application configuration using python-dotenv."""

from dotenv import load_dotenv
import os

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


# Configuration values with validation
DEFAULT_PROVIDER = _get_env_str("DEFAULT_PROVIDER", "mock")

_raw_latency = _get_env_float("MOCK_LATENCY_SECONDS", 0.05)
if _raw_latency < 0:
    raise ValueError("MOCK_LATENCY_SECONDS must be non-negative")
MOCK_LATENCY_SECONDS = _raw_latency

_raw_error_rate = _get_env_float("MOCK_ERROR_RATE", 0.0)
if not 0.0 <= _raw_error_rate <= 1.0:
    raise ValueError("MOCK_ERROR_RATE must be between 0.0 and 1.0")
MOCK_ERROR_RATE = _raw_error_rate