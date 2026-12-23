"""SQLite-backed persistence for gateway API keys, rate limits, and token quotas."""

from __future__ import annotations

import json
import math
import os
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from app.config import (
    API_KEY_PREFIX,
    DATABASE_PATH,
    DB_BUSY_TIMEOUT_MS,
    DEFAULT_KEY_DAILY_TOKEN_LIMIT,
    DEFAULT_KEY_MONTHLY_TOKEN_LIMIT,
    DEFAULT_KEY_REQUESTS_PER_MINUTE,
    DEFAULT_KEY_TOKENS_PER_MINUTE,
    _hash_key,
)
from app.errors import AuthenticationError, ProviderError, RateLimitError

UTC = timezone.utc


def _utc_now_default() -> datetime:
    return datetime.now(UTC)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _to_iso(dt: datetime) -> str:
    return _normalize_utc(dt).isoformat()


def _parse_iso(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return _normalize_utc(dt)


def _window_keys_and_resets(now: datetime) -> Dict[str, Tuple[str, int]]:
    """Compute UTC window keys and seconds until reset for minute, day, and month."""
    now_utc = _normalize_utc(now)

    next_minute = now_utc.replace(second=0, microsecond=0) + timedelta(minutes=1)
    minute_reset = max(1, math.ceil((next_minute - now_utc).total_seconds()))

    next_day = now_utc.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    day_reset = max(1, math.ceil((next_day - now_utc).total_seconds()))

    if now_utc.month == 12:
        next_month = now_utc.replace(year=now_utc.year + 1, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    else:
        next_month = now_utc.replace(month=now_utc.month + 1, day=1, hour=0, minute=0, second=0, microsecond=0)
    month_reset = max(1, math.ceil((next_month - now_utc).total_seconds()))

    return {
        "minute": (now_utc.strftime("%Y-%m-%dT%H:%M"), minute_reset),
        "day": (now_utc.strftime("%Y-%m-%d"), day_reset),
        "month": (now_utc.strftime("%Y-%m"), month_reset),
    }


@dataclass
class APIKeyRecord:
    """Safe representation of a persistent gateway API key (never contains raw key or hash)."""

    id: str
    name: str
    key_prefix: str
    created_at: str
    expires_at: Optional[str]
    revoked_at: Optional[str]
    last_used_at: Optional[str]
    rotated_from_id: Optional[str]
    requests_per_minute: int
    tokens_per_minute: int
    daily_token_limit: int
    monthly_token_limit: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_active(self, now: Optional[datetime] = None) -> bool:
        """Return True if key is neither revoked nor expired."""
        if self.revoked_at is not None:
            return False
        if self.expires_at is not None:
            check_now = _normalize_utc(now or _utc_now_default())
            exp_dt = _parse_iso(self.expires_at)
            if exp_dt is not None and check_now >= exp_dt:
                return False
        return True


class SQLiteAPIKeyStore:
    """
    Thread-safe, transactionally atomic SQLite store for persistent API keys and quotas.

    - Uses WAL mode and busy_timeout for concurrency.
    - Uses short-lived connections and BEGIN IMMEDIATE transactions; never holds DB locks across I/O.
    - Stores only SHA-256 hashes of raw keys.
    """

    def __init__(
        self,
        db_path: str = DATABASE_PATH,
        busy_timeout_ms: int = DB_BUSY_TIMEOUT_MS,
        clock: Optional[Callable[[], datetime]] = None,
    ):
        self._db_path = db_path
        self._busy_timeout_ms = busy_timeout_ms
        self._clock = clock or _utc_now_default
        self._write_lock = threading.RLock()
        self._initialized = False

    def now(self) -> datetime:
        return _normalize_utc(self._clock())

    def set_clock(self, clock: Optional[Callable[[], datetime]]) -> None:
        """Override clock (for deterministic testing)."""
        self._clock = clock or _utc_now_default

    def _connect(self) -> sqlite3.Connection:
        if self._db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self._db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(
            self._db_path,
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)}")
        conn.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def initialize(self) -> None:
        """Create required SQLite schema if not already present."""
        with self._write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NULL,
                    revoked_at TEXT NULL,
                    last_used_at TEXT NULL,
                    rotated_from_id TEXT NULL,
                    requests_per_minute INTEGER NOT NULL,
                    tokens_per_minute INTEGER NOT NULL,
                    daily_token_limit INTEGER NOT NULL,
                    monthly_token_limit INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usage_windows (
                    key_id TEXT NOT NULL,
                    window_type TEXT NOT NULL,
                    window_key TEXT NOT NULL,
                    request_count INTEGER NOT NULL DEFAULT 0,
                    estimated_tokens INTEGER NOT NULL DEFAULT 0,
                    actual_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (key_id, window_type, window_key),
                    FOREIGN KEY (key_id) REFERENCES api_keys(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS token_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    key_id TEXT NOT NULL,
                    minute_window TEXT NOT NULL,
                    day_window TEXT NOT NULL,
                    month_window TEXT NOT NULL,
                    reserved_tokens INTEGER NOT NULL,
                    actual_tokens INTEGER NULL,
                    accounting_source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    reconciled_at TEXT NULL,
                    FOREIGN KEY (key_id) REFERENCES api_keys(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_reservations_key ON token_reservations(key_id)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    request_id TEXT PRIMARY KEY,
                    key_id TEXT NULL,
                    key_prefix TEXT NULL,
                    requested_model TEXT NOT NULL,
                    selected_provider TEXT NULL,
                    selected_model TEXT NULL,
                    routing_strategy TEXT NULL,
                    task_type TEXT NULL,
                    is_streaming INTEGER NOT NULL DEFAULT 0,
                    status_code INTEGER NOT NULL,
                    outcome TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    ttft_ms REAL NULL,
                    prompt_tokens INTEGER NULL,
                    completion_tokens INTEGER NULL,
                    total_tokens INTEGER NULL,
                    usage_source TEXT NOT NULL,
                    estimated_cost_usd REAL NULL,
                    cost_source TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT NULL,
                    cache_status TEXT NULL,
                    routing_reason TEXT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Backward-compatible schema migration for existing P8/P9 databases
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(request_logs)").fetchall()
            }
            if "cache_status" not in existing_cols:
                conn.execute("ALTER TABLE request_logs ADD COLUMN cache_status TEXT NULL")
            if "routing_reason" not in existing_cols:
                conn.execute("ALTER TABLE request_logs ADD COLUMN routing_reason TEXT NULL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS provider_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    is_fallback INTEGER NOT NULL DEFAULT 0,
                    outcome TEXT NOT NULL,
                    status_code INTEGER NULL,
                    latency_ms REAL NOT NULL,
                    error_type TEXT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (request_id) REFERENCES request_logs(request_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_request_logs_key_created ON request_logs(key_id, created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_request_logs_provider_model ON request_logs(selected_provider, selected_model)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_request_logs_outcome ON request_logs(outcome)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_provider_attempts_request_id ON provider_attempts(request_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_provider_attempts_provider ON provider_attempts(provider, model)")

            # P12 schema versioning table (deterministic, idempotent across fresh & upgraded DBs)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )
                """
            )
            now_iso = _to_iso(self.now())
            for ver, name in (
                (1, "p8_initial_keys_quotas"),
                (2, "p9_usage_telemetry_logs"),
                (3, "p10_routing_cache_columns"),
                (4, "p12_schema_versioning"),
            ):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO schema_migrations (version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (ver, name, now_iso),
                )
        self._initialized = True

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> APIKeyRecord:
        try:
            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        except json.JSONDecodeError:
            metadata = {}
        return APIKeyRecord(
            id=row["id"],
            name=row["name"],
            key_prefix=row["key_prefix"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            revoked_at=row["revoked_at"],
            last_used_at=row["last_used_at"],
            rotated_from_id=row["rotated_from_id"],
            requests_per_minute=row["requests_per_minute"],
            tokens_per_minute=row["tokens_per_minute"],
            daily_token_limit=row["daily_token_limit"],
            monthly_token_limit=row["monthly_token_limit"],
            metadata=metadata if isinstance(metadata, dict) else {},
        )

    @staticmethod
    def _validate_limits(
        requests_per_minute: int,
        tokens_per_minute: int,
        daily_token_limit: int,
        monthly_token_limit: int,
    ) -> None:
        for field_name, val in (
            ("requests_per_minute", requests_per_minute),
            ("tokens_per_minute", tokens_per_minute),
            ("daily_token_limit", daily_token_limit),
            ("monthly_token_limit", monthly_token_limit),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ProviderError(
                    message=f"{field_name} must be an integer >= 1",
                    status_code=422,
                    retryable=False,
                    error_type="invalid_request_error",
                )

    @staticmethod
    def _generate_raw_key() -> tuple[str, str, str]:
        raw_key = f"{API_KEY_PREFIX}{secrets.token_hex(32)}"
        prefix = raw_key[: min(len(raw_key), len(API_KEY_PREFIX) + 8)]
        key_hash = _hash_key(raw_key)
        return raw_key, prefix, key_hash

    def create_key(
        self,
        name: str,
        expires_at: Optional[datetime] = None,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        daily_token_limit: Optional[int] = None,
        monthly_token_limit: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[APIKeyRecord, str]:
        """Create a new persistent API key and return (record, one_time_raw_key)."""
        self._ensure_initialized()
        clean_name = (name or "").strip()
        if not clean_name:
            raise ProviderError(
                message="API key name must not be empty",
                status_code=422,
                retryable=False,
                error_type="invalid_request_error",
            )

        rpm = requests_per_minute if requests_per_minute is not None else DEFAULT_KEY_REQUESTS_PER_MINUTE
        tpm = tokens_per_minute if tokens_per_minute is not None else DEFAULT_KEY_TOKENS_PER_MINUTE
        daily = daily_token_limit if daily_token_limit is not None else DEFAULT_KEY_DAILY_TOKEN_LIMIT
        monthly = monthly_token_limit if monthly_token_limit is not None else DEFAULT_KEY_MONTHLY_TOKEN_LIMIT
        self._validate_limits(rpm, tpm, daily, monthly)

        now_dt = self.now()
        exp_iso: Optional[str] = None
        if expires_at is not None:
            exp_utc = _normalize_utc(expires_at)
            if exp_utc <= now_dt:
                raise ProviderError(
                    message="expires_at must be in the future",
                    status_code=422,
                    retryable=False,
                    error_type="invalid_request_error",
                )
            exp_iso = _to_iso(exp_utc)

        key_id = f"key_{secrets.token_hex(8)}"
        raw_key, key_prefix, key_hash = self._generate_raw_key()
        now_iso = _to_iso(now_dt)
        meta_json = json.dumps(metadata or {})

        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    id, name, key_prefix, key_hash, created_at, expires_at,
                    revoked_at, last_used_at, rotated_from_id,
                    requests_per_minute, tokens_per_minute, daily_token_limit, monthly_token_limit,
                    metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    key_id,
                    clean_name,
                    key_prefix,
                    key_hash,
                    now_iso,
                    exp_iso,
                    rpm,
                    tpm,
                    daily,
                    monthly,
                    meta_json,
                ),
            )
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()

        return self._row_to_record(row), raw_key

    def list_keys(self, include_revoked: bool = True) -> List[APIKeyRecord]:
        """List stored API key metadata (never returns raw keys or hashes)."""
        self._ensure_initialized()
        with self._read_conn() as conn:
            if include_revoked:
                rows = conn.execute(
                    "SELECT * FROM api_keys ORDER BY created_at DESC, id DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM api_keys WHERE revoked_at IS NULL ORDER BY created_at DESC, id DESC"
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_key(self, key_id: str) -> Optional[APIKeyRecord]:
        """Fetch a single key by ID (without raw key or hash)."""
        self._ensure_initialized()
        with self._read_conn() as conn:
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def update_key(
        self,
        key_id: str,
        name: Optional[str] = None,
        expires_at: Optional[datetime] = None,
        clear_expiration: bool = False,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        daily_token_limit: Optional[int] = None,
        monthly_token_limit: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> APIKeyRecord:
        """Update permitted metadata and limits for an existing key."""
        self._ensure_initialized()
        now_dt = self.now()

        with self._write_tx() as conn:
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            if not row:
                raise ProviderError(
                    message=f"API key '{key_id}' not found",
                    status_code=404,
                    retryable=False,
                    error_type="not_found_error",
                )

            new_name = row["name"]
            if name is not None:
                clean_name = name.strip()
                if not clean_name:
                    raise ProviderError(
                        message="API key name must not be empty",
                        status_code=422,
                        retryable=False,
                        error_type="invalid_request_error",
                    )
                new_name = clean_name

            new_exp = row["expires_at"]
            if clear_expiration:
                new_exp = None
            elif expires_at is not None:
                exp_utc = _normalize_utc(expires_at)
                if exp_utc <= now_dt:
                    raise ProviderError(
                        message="expires_at must be in the future",
                        status_code=422,
                        retryable=False,
                        error_type="invalid_request_error",
                    )
                new_exp = _to_iso(exp_utc)

            rpm = requests_per_minute if requests_per_minute is not None else row["requests_per_minute"]
            tpm = tokens_per_minute if tokens_per_minute is not None else row["tokens_per_minute"]
            daily = daily_token_limit if daily_token_limit is not None else row["daily_token_limit"]
            monthly = monthly_token_limit if monthly_token_limit is not None else row["monthly_token_limit"]
            self._validate_limits(rpm, tpm, daily, monthly)

            meta_json = json.dumps(metadata) if metadata is not None else row["metadata_json"]

            conn.execute(
                """
                UPDATE api_keys
                SET name = ?, expires_at = ?, requests_per_minute = ?, tokens_per_minute = ?,
                    daily_token_limit = ?, monthly_token_limit = ?, metadata_json = ?
                WHERE id = ?
                """,
                (new_name, new_exp, rpm, tpm, daily, monthly, meta_json, key_id),
            )
            updated = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_record(updated)

    def revoke_key(self, key_id: str) -> APIKeyRecord:
        """Revoke an API key immediately."""
        self._ensure_initialized()
        now_iso = _to_iso(self.now())
        with self._write_tx() as conn:
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            if not row:
                raise ProviderError(
                    message=f"API key '{key_id}' not found",
                    status_code=404,
                    retryable=False,
                    error_type="not_found_error",
                )
            if row["revoked_at"] is None:
                conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE id = ?",
                    (now_iso, key_id),
                )
            updated = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_record(updated)

    def rotate_key(
        self,
        key_id: str,
        name: Optional[str] = None,
        expires_at: Optional[datetime] = None,
        clear_expiration: bool = False,
    ) -> Tuple[APIKeyRecord, str]:
        """
        Atomically rotate an API key:
        - Immediately revokes the old key in the same transaction.
        - Issues a new key inheriting limits and metadata (with optional name/expiration overrides).
        """
        self._ensure_initialized()
        now_dt = self.now()
        now_iso = _to_iso(now_dt)

        with self._write_tx() as conn:
            old_row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            if not old_row:
                raise ProviderError(
                    message=f"API key '{key_id}' not found",
                    status_code=404,
                    retryable=False,
                    error_type="not_found_error",
                )
            if old_row["revoked_at"] is not None:
                raise ProviderError(
                    message=f"Cannot rotate already revoked API key '{key_id}'",
                    status_code=400,
                    retryable=False,
                    error_type="invalid_request_error",
                )

            new_name = old_row["name"]
            if name is not None:
                clean = name.strip()
                if not clean:
                    raise ProviderError(
                        message="API key name must not be empty",
                        status_code=422,
                        retryable=False,
                        error_type="invalid_request_error",
                    )
                new_name = clean

            new_exp = old_row["expires_at"]
            if clear_expiration:
                new_exp = None
            elif expires_at is not None:
                exp_utc = _normalize_utc(expires_at)
                if exp_utc <= now_dt:
                    raise ProviderError(
                        message="expires_at must be in the future",
                        status_code=422,
                        retryable=False,
                        error_type="invalid_request_error",
                    )
                new_exp = _to_iso(exp_utc)

            new_id = f"key_{secrets.token_hex(8)}"
            raw_key, key_prefix, key_hash = self._generate_raw_key()

            conn.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE id = ?",
                (now_iso, key_id),
            )
            conn.execute(
                """
                INSERT INTO api_keys (
                    id, name, key_prefix, key_hash, created_at, expires_at,
                    revoked_at, last_used_at, rotated_from_id,
                    requests_per_minute, tokens_per_minute, daily_token_limit, monthly_token_limit,
                    metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id,
                    new_name,
                    key_prefix,
                    key_hash,
                    now_iso,
                    new_exp,
                    key_id,
                    old_row["requests_per_minute"],
                    old_row["tokens_per_minute"],
                    old_row["daily_token_limit"],
                    old_row["monthly_token_limit"],
                    old_row["metadata_json"],
                ),
            )
            new_row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (new_id,)).fetchone()

        return self._row_to_record(new_row), raw_key

    def authenticate_key(self, raw_key: str) -> Tuple[Optional[APIKeyRecord], Optional[str]]:
        """
        Verify a raw gateway API key against persistent keys.

        Returns:
            (APIKeyRecord, None) if active and valid
            (None, "key_revoked") if matched but revoked
            (None, "key_expired") if matched but expired
            (None, None) if no persistent key matches
        """
        self._ensure_initialized()
        if not raw_key:
            return None, None

        candidate_hash = _hash_key(raw_key)
        now_dt = self.now()
        now_iso = _to_iso(now_dt)

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?",
                (candidate_hash,),
            ).fetchone()
            if not row:
                return None, None

            if not secrets.compare_digest(row["key_hash"], candidate_hash):
                return None, None

            if row["revoked_at"] is not None:
                return None, "key_revoked"

            exp_dt = _parse_iso(row["expires_at"])
            if exp_dt is not None and now_dt >= exp_dt:
                return None, "key_expired"

            conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                (now_iso, row["id"]),
            )
            updated = conn.execute("SELECT * FROM api_keys WHERE id = ?", (row["id"],)).fetchone()
            return self._row_to_record(updated), None

    def check_and_reserve(self, key_id: str, reserved_tokens: int) -> str:
        """
        Atomically check RPM, TPM, daily token quota, and monthly token quota,
        then increment counters and create a token reservation inside one transaction.
        """
        self._ensure_initialized()
        tokens_to_reserve = max(1, int(reserved_tokens))
        now_dt = self.now()
        now_iso = _to_iso(now_dt)
        windows = _window_keys_and_resets(now_dt)
        min_key, min_reset = windows["minute"]
        day_key, day_reset = windows["day"]
        month_key, month_reset = windows["month"]

        reservation_id = f"res_{secrets.token_hex(12)}"

        with self._write_tx() as conn:
            key_row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            if not key_row:
                raise AuthenticationError("Invalid API key", status_code=401, code="invalid_api_key")
            if key_row["revoked_at"] is not None:
                raise AuthenticationError("API key has been revoked", status_code=401, code="key_revoked")
            exp_dt = _parse_iso(key_row["expires_at"])
            if exp_dt is not None and now_dt >= exp_dt:
                raise AuthenticationError("API key has expired", status_code=401, code="key_expired")

            def _get_window(w_type: str, w_key: str) -> Tuple[int, int]:
                w_row = conn.execute(
                    """
                    SELECT request_count, total_tokens
                    FROM usage_windows
                    WHERE key_id = ? AND window_type = ? AND window_key = ?
                    """,
                    (key_id, w_type, w_key),
                ).fetchone()
                if not w_row:
                    return 0, 0
                return int(w_row["request_count"]), int(w_row["total_tokens"])

            min_reqs, min_tokens = _get_window("minute", min_key)
            _, day_tokens = _get_window("day", day_key)
            _, month_tokens = _get_window("month", month_key)

            if min_reqs + 1 > key_row["requests_per_minute"]:
                raise RateLimitError(
                    message=f"Rate limit exceeded: requests_per_minute ({key_row['requests_per_minute']}) reached",
                    status_code=429,
                    error_type="rate_limit_error",
                    code="rate_limit_exceeded",
                    retry_after=min_reset,
                )

            if min_tokens + tokens_to_reserve > key_row["tokens_per_minute"]:
                raise RateLimitError(
                    message=f"Rate limit exceeded: tokens_per_minute ({key_row['tokens_per_minute']}) reached",
                    status_code=429,
                    error_type="rate_limit_error",
                    code="rate_limit_exceeded",
                    retry_after=min_reset,
                )

            if day_tokens + tokens_to_reserve > key_row["daily_token_limit"]:
                raise RateLimitError(
                    message=f"Daily token quota ({key_row['daily_token_limit']}) exceeded",
                    status_code=429,
                    error_type="insufficient_quota",
                    code="quota_exceeded",
                    retry_after=day_reset,
                )

            if month_tokens + tokens_to_reserve > key_row["monthly_token_limit"]:
                raise RateLimitError(
                    message=f"Monthly token quota ({key_row['monthly_token_limit']}) exceeded",
                    status_code=429,
                    error_type="insufficient_quota",
                    code="quota_exceeded",
                    retry_after=month_reset,
                )

            for w_type, w_key in (("minute", min_key), ("day", day_key), ("month", month_key)):
                conn.execute(
                    """
                    INSERT INTO usage_windows (
                        key_id, window_type, window_key, request_count,
                        estimated_tokens, actual_tokens, total_tokens, updated_at
                    ) VALUES (?, ?, ?, 1, ?, 0, ?, ?)
                    ON CONFLICT(key_id, window_type, window_key) DO UPDATE SET
                        request_count = usage_windows.request_count + 1,
                        estimated_tokens = usage_windows.estimated_tokens + excluded.estimated_tokens,
                        total_tokens = usage_windows.total_tokens + excluded.total_tokens,
                        updated_at = excluded.updated_at
                    """,
                    (key_id, w_type, w_key, tokens_to_reserve, tokens_to_reserve, now_iso),
                )

            conn.execute(
                """
                INSERT INTO token_reservations (
                    reservation_id, key_id, minute_window, day_window, month_window,
                    reserved_tokens, actual_tokens, accounting_source, status, created_at, reconciled_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'estimated', 'reserved', ?, NULL)
                """,
                (reservation_id, key_id, min_key, day_key, month_key, tokens_to_reserve, now_iso),
            )

        return reservation_id

    def reconcile_reservation(
        self,
        reservation_id: str,
        actual_tokens: Optional[int] = None,
        accounting_source: str = "provider_reported",
    ) -> None:
        """
        Reconcile a token reservation once execution completes, fails, or is cancelled.

        - If actual_tokens is provided with 'provider_reported': converts reserved estimate to exact actual usage.
        - If actual_tokens is provided with 'estimated_stream': adjusts estimated usage to streamed token estimate.
        - If actual_tokens is None (e.g. 'failed_retained' or 'cancelled_retained'): retains the initial reservation
          to prevent quota-bypass abuse.
        """
        self._ensure_initialized()
        now_iso = _to_iso(self.now())

        with self._write_tx() as conn:
            res = conn.execute(
                "SELECT * FROM token_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            if not res or res["status"] == "reconciled":
                return

            reserved = int(res["reserved_tokens"])
            key_id = res["key_id"]
            windows = (
                ("minute", res["minute_window"]),
                ("day", res["day_window"]),
                ("month", res["month_window"]),
            )

            if actual_tokens is not None:
                actual = max(0, int(actual_tokens))
                delta = actual - reserved
                for w_type, w_key in windows:
                    if accounting_source == "provider_reported":
                        conn.execute(
                            """
                            UPDATE usage_windows
                            SET estimated_tokens = MAX(0, estimated_tokens - ?),
                                actual_tokens = actual_tokens + ?,
                                total_tokens = MAX(0, total_tokens + ?),
                                updated_at = ?
                            WHERE key_id = ? AND window_type = ? AND window_key = ?
                            """,
                            (reserved, actual, delta, now_iso, key_id, w_type, w_key),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE usage_windows
                            SET estimated_tokens = MAX(0, estimated_tokens + ?),
                                total_tokens = MAX(0, total_tokens + ?),
                                updated_at = ?
                            WHERE key_id = ? AND window_type = ? AND window_key = ?
                            """,
                            (delta, delta, now_iso, key_id, w_type, w_key),
                        )

            conn.execute(
                """
                UPDATE token_reservations
                SET actual_tokens = ?, accounting_source = ?, status = 'reconciled', reconciled_at = ?
                WHERE reservation_id = ?
                """,
                (actual_tokens, accounting_source, now_iso, reservation_id),
            )

    def get_usage_summary(self, key_id: str) -> Dict[str, Dict[str, int]]:
        """Return current minute, day, and month usage counters for a key."""
        self._ensure_initialized()
        windows = _window_keys_and_resets(self.now())
        summary: Dict[str, Dict[str, int]] = {}
        with self._read_conn() as conn:
            for w_type, (w_key, _) in windows.items():
                row = conn.execute(
                    """
                    SELECT request_count, estimated_tokens, actual_tokens, total_tokens
                    FROM usage_windows
                    WHERE key_id = ? AND window_type = ? AND window_key = ?
                    """,
                    (key_id, w_type, w_key),
                ).fetchone()
                if row:
                    summary[w_type] = {
                        "request_count": int(row["request_count"]),
                        "estimated_tokens": int(row["estimated_tokens"]),
                        "actual_tokens": int(row["actual_tokens"]),
                        "total_tokens": int(row["total_tokens"]),
                    }
                else:
                    summary[w_type] = {
                        "request_count": 0,
                        "estimated_tokens": 0,
                        "actual_tokens": 0,
                        "total_tokens": 0,
                    }
        return summary

    def record_request_telemetry(
        self,
        request_log: Dict[str, Any],
        attempts: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Persist one logical request_logs row and any associated provider_attempts atomically."""
        self._ensure_initialized()
        created_at = request_log.get("created_at") or _to_iso(self.now())

        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO request_logs (
                    request_id, key_id, key_prefix, requested_model,
                    selected_provider, selected_model, routing_strategy, task_type,
                    is_streaming, status_code, outcome, latency_ms, ttft_ms,
                    prompt_tokens, completion_tokens, total_tokens, usage_source,
                    estimated_cost_usd, cost_source, retry_count, fallback_used,
                    error_code, cache_status, routing_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_log["request_id"],
                    request_log.get("key_id"),
                    request_log.get("key_prefix"),
                    request_log["requested_model"],
                    request_log.get("selected_provider"),
                    request_log.get("selected_model"),
                    request_log.get("routing_strategy"),
                    request_log.get("task_type"),
                    1 if request_log.get("is_streaming") else 0,
                    int(request_log["status_code"]),
                    request_log["outcome"],
                    float(request_log["latency_ms"]),
                    request_log.get("ttft_ms"),
                    request_log.get("prompt_tokens"),
                    request_log.get("completion_tokens"),
                    request_log.get("total_tokens"),
                    request_log.get("usage_source", "unknown"),
                    request_log.get("estimated_cost_usd"),
                    request_log.get("cost_source", "unknown_usage"),
                    int(request_log.get("retry_count", 0)),
                    1 if request_log.get("fallback_used") else 0,
                    request_log.get("error_code"),
                    request_log.get("cache_status"),
                    request_log.get("routing_reason"),
                    created_at,
                ),
            )
            if attempts:
                conn.execute(
                    "DELETE FROM provider_attempts WHERE request_id = ?",
                    (request_log["request_id"],),
                )
                for att in attempts:
                    conn.execute(
                        """
                        INSERT INTO provider_attempts (
                            request_id, attempt_number, provider, model, is_fallback,
                            outcome, status_code, latency_ms, error_type, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            request_log["request_id"],
                            int(att["attempt_number"]),
                            att["provider"],
                            att["model"],
                            1 if att.get("is_fallback") else 0,
                            att["outcome"],
                            att.get("status_code"),
                            float(att["latency_ms"]),
                            att.get("error_type"),
                            att.get("created_at") or created_at,
                        ),
                    )

    @staticmethod
    def _build_request_filters(
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        key_id: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if start is not None:
            clauses.append("created_at >= ?")
            params.append(_to_iso(start))
        if end is not None:
            clauses.append("created_at <= ?")
            params.append(_to_iso(end))
        if key_id is not None:
            clauses.append("key_id = ?")
            params.append(key_id)
        if provider is not None:
            clauses.append("selected_provider = ?")
            params.append(provider)
        if model is not None:
            clauses.append("selected_model = ?")
            params.append(model)
        if outcome is not None:
            clauses.append("outcome = ?")
            params.append(outcome)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return where_sql, params

    @staticmethod
    def _aggregate_rows(rows: List[sqlite3.Row]) -> Dict[str, Any]:
        total = len(rows)
        success_count = sum(1 for r in rows if r["outcome"] == "success")
        failure_count = total - success_count
        reported_tokens = sum(
            int(r["total_tokens"] or 0) for r in rows if r["usage_source"] == "provider_reported"
        )
        estimated_tokens = sum(
            int(r["total_tokens"] or 0) for r in rows if r["usage_source"] == "estimated"
        )
        total_tokens = sum(int(r["total_tokens"] or 0) for r in rows)
        known_costs = [float(r["estimated_cost_usd"]) for r in rows if r["estimated_cost_usd"] is not None]
        total_cost = round(sum(known_costs), 8)
        unknown_cost_requests = sum(1 for r in rows if r["estimated_cost_usd"] is None)
        avg_latency = round(sum(float(r["latency_ms"]) for r in rows) / total, 3) if total else 0.0
        retry_requests = sum(1 for r in rows if int(r["retry_count"] or 0) > 0)
        fallback_requests = sum(1 for r in rows if int(r["fallback_used"] or 0) == 1)
        return {
            "total_requests": total,
            "success_count": success_count,
            "failure_count": failure_count,
            "reported_tokens": reported_tokens,
            "estimated_tokens": estimated_tokens,
            "total_tokens": total_tokens,
            "total_estimated_cost_usd": total_cost,
            "unknown_cost_requests": unknown_cost_requests,
            "avg_latency_ms": avg_latency,
            "retry_rate": round(retry_requests / total, 4) if total else 0.0,
            "fallback_rate": round(fallback_requests / total, 4) if total else 0.0,
        }

    def get_analytics_summary(
        self,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        key_id: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Aggregate usage, cost, latency, and reliability telemetry across logical requests."""
        self._ensure_initialized()
        where_sql, params = self._build_request_filters(
            start=start, end=end, key_id=key_id, provider=provider, model=model
        )
        with self._read_conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM request_logs {where_sql} ORDER BY created_at DESC",
                params,
            ).fetchall()

        summary = self._aggregate_rows(rows)

        by_provider_groups: Dict[str, List[sqlite3.Row]] = {}
        by_model_groups: Dict[str, List[sqlite3.Row]] = {}
        by_key_groups: Dict[str, List[sqlite3.Row]] = {}

        for row in rows:
            p_name = row["selected_provider"] or "unrouted"
            m_name = row["selected_model"] or row["requested_model"]
            k_name = row["key_id"] or "unauthenticated_or_compat"
            by_provider_groups.setdefault(p_name, []).append(row)
            by_model_groups.setdefault(m_name, []).append(row)
            by_key_groups.setdefault(k_name, []).append(row)

        summary["by_provider"] = {
            k: self._aggregate_rows(v) for k, v in sorted(by_provider_groups.items())
        }
        summary["by_model"] = {
            k: self._aggregate_rows(v) for k, v in sorted(by_model_groups.items())
        }
        summary["by_key"] = {
            k: self._aggregate_rows(v) for k, v in sorted(by_key_groups.items())
        }
        return summary

    def get_overview_analytics(
        self,
        hours: int = 24,
        bucket_minutes: Optional[int] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Return overview KPIs and bucketed time-series from SQLite request_logs."""
        self._ensure_initialized()
        now_dt = self.now()
        eff_end = _normalize_utc(end) if end is not None else now_dt
        if start is not None:
            eff_start = _normalize_utc(start)
        else:
            eff_start = eff_end - timedelta(hours=max(1, int(hours)))

        span_seconds = max(60.0, (eff_end - eff_start).total_seconds())
        if bucket_minutes is None:
            bucket_minutes = 60 if span_seconds <= 48 * 3600 else 1440
        bucket_minutes = max(1, int(bucket_minutes))
        bucket_seconds = bucket_minutes * 60

        with self._read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM request_logs
                WHERE created_at >= ? AND created_at <= ?
                ORDER BY created_at ASC
                """,
                (_to_iso(eff_start), _to_iso(eff_end)),
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT request_id, key_id, key_prefix, requested_model,
                       selected_provider, selected_model, routing_strategy,
                       is_streaming, status_code, outcome, latency_ms, ttft_ms,
                       total_tokens, usage_source, estimated_cost_usd, cost_source,
                       retry_count, fallback_used, cache_status, created_at
                FROM request_logs
                ORDER BY created_at DESC
                LIMIT 10
                """
            ).fetchall()

            now_iso = _to_iso(now_dt)
            total_keys_row = conn.execute("SELECT COUNT(*) AS cnt FROM api_keys").fetchone()
            active_keys_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM api_keys
                WHERE revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)
                """,
                (now_iso,),
            ).fetchone()

        total_requests = len(rows)
        success_count = sum(
            1 for r in rows if r["outcome"] in ("success", "cache_hit") or int(r["status_code"]) < 400
        )
        failure_count = total_requests - success_count
        cache_hits = sum(
            1
            for r in rows
            if r["outcome"] == "cache_hit"
            or ("cache_status" in r.keys() and r["cache_status"] == "hit")
        )
        cache_misses = sum(
            1 for r in rows if "cache_status" in r.keys() and r["cache_status"] == "miss"
        )
        reported_tokens = sum(
            int(r["total_tokens"] or 0) for r in rows if r["usage_source"] == "provider_reported"
        )
        estimated_tokens = sum(
            int(r["total_tokens"] or 0) for r in rows if r["usage_source"] == "estimated"
        )
        total_tokens = sum(int(r["total_tokens"] or 0) for r in rows)
        known_costs = [float(r["estimated_cost_usd"]) for r in rows if r["estimated_cost_usd"] is not None]
        total_cost = round(sum(known_costs), 8)
        unknown_cost_requests = sum(1 for r in rows if r["estimated_cost_usd"] is None)
        avg_latency = round(sum(float(r["latency_ms"]) for r in rows) / total_requests, 3) if total_requests else 0.0
        ttft_vals = [float(r["ttft_ms"]) for r in rows if r["ttft_ms"] is not None]
        avg_ttft = round(sum(ttft_vals) / len(ttft_vals), 3) if ttft_vals else None

        # Align bucket floor to bucket_seconds in UTC epoch
        start_epoch = int(eff_start.timestamp() // bucket_seconds) * bucket_seconds
        end_epoch = int(eff_end.timestamp() // bucket_seconds) * bucket_seconds
        num_buckets = ((end_epoch - start_epoch) // bucket_seconds) + 1
        if num_buckets > 168:
            # Clamp bucket generation by enlarging bucket size if a huge date span was queried
            step = math.ceil(num_buckets / 168)
            bucket_seconds *= step
            bucket_minutes *= step
            start_epoch = int(eff_start.timestamp() // bucket_seconds) * bucket_seconds
            end_epoch = int(eff_end.timestamp() // bucket_seconds) * bucket_seconds

        buckets: Dict[int, Dict[str, Any]] = {}
        ep = start_epoch
        while ep <= end_epoch:
            buckets[ep] = {
                "bucket_start": _to_iso(datetime.fromtimestamp(ep, tz=UTC)),
                "requests": 0,
                "errors": 0,
                "cache_hits": 0,
                "tokens": 0,
                "estimated_cost_usd": 0.0,
                "_lat_sum": 0.0,
            }
            ep += bucket_seconds

        for r in rows:
            dt = _parse_iso(r["created_at"])
            if dt is None:
                continue
            b_ep = int(dt.timestamp() // bucket_seconds) * bucket_seconds
            entry = buckets.get(b_ep)
            if entry is None:
                entry = {
                    "bucket_start": _to_iso(datetime.fromtimestamp(b_ep, tz=UTC)),
                    "requests": 0,
                    "errors": 0,
                    "cache_hits": 0,
                    "tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "_lat_sum": 0.0,
                }
                buckets[b_ep] = entry
            entry["requests"] += 1
            if not (r["outcome"] in ("success", "cache_hit") or int(r["status_code"]) < 400):
                entry["errors"] += 1
            if r["outcome"] == "cache_hit" or ("cache_status" in r.keys() and r["cache_status"] == "hit"):
                entry["cache_hits"] += 1
            entry["tokens"] += int(r["total_tokens"] or 0)
            if r["estimated_cost_usd"] is not None:
                entry["estimated_cost_usd"] = round(
                    entry["estimated_cost_usd"] + float(r["estimated_cost_usd"]), 8
                )
            entry["_lat_sum"] += float(r["latency_ms"])

        timeseries: List[Dict[str, Any]] = []
        for b_ep in sorted(buckets.keys()):
            b = buckets[b_ep]
            req_n = b["requests"]
            lat_sum = b.pop("_lat_sum")
            b["avg_latency_ms"] = round(lat_sum / req_n, 3) if req_n else 0.0
            timeseries.append(b)

        recent_requests = [
            {
                "request_id": r["request_id"],
                "key_id": r["key_id"],
                "key_prefix": r["key_prefix"],
                "requested_model": r["requested_model"],
                "selected_provider": r["selected_provider"],
                "selected_model": r["selected_model"],
                "routing_strategy": r["routing_strategy"],
                "is_streaming": bool(r["is_streaming"]),
                "status_code": int(r["status_code"]),
                "outcome": r["outcome"],
                "latency_ms": float(r["latency_ms"]),
                "ttft_ms": r["ttft_ms"],
                "total_tokens": r["total_tokens"],
                "usage_source": r["usage_source"],
                "estimated_cost_usd": r["estimated_cost_usd"],
                "cost_source": r["cost_source"],
                "retry_count": int(r["retry_count"]),
                "fallback_used": bool(r["fallback_used"]),
                "cache_status": r["cache_status"],
                "created_at": r["created_at"],
            }
            for r in recent_rows
        ]

        return {
            "window": {
                "start": _to_iso(eff_start),
                "end": _to_iso(eff_end),
                "bucket_minutes": bucket_minutes,
            },
            "kpis": {
                "total_requests": total_requests,
                "success_count": success_count,
                "failure_count": failure_count,
                "success_rate": round(success_count / total_requests, 4) if total_requests else 0.0,
                "cache_hits": cache_hits,
                "cache_misses": cache_misses,
                "cache_hit_rate": round(cache_hits / total_requests, 4) if total_requests else 0.0,
                "reported_tokens": reported_tokens,
                "estimated_tokens": estimated_tokens,
                "total_tokens": total_tokens,
                "total_estimated_cost_usd": total_cost,
                "unknown_cost_requests": unknown_cost_requests,
                "avg_latency_ms": avg_latency,
                "avg_ttft_ms": avg_ttft,
                "active_keys_count": int(active_keys_row["cnt"]) if active_keys_row else 0,
                "total_keys_count": int(total_keys_row["cnt"]) if total_keys_row else 0,
            },
            "timeseries": timeseries,
            "recent_requests": recent_requests,
        }

    def get_key_analytics(
        self,
        key_id: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Return usage, cost, and current quota consumption/remaining limits for a key."""
        self._ensure_initialized()
        record = self.get_key(key_id)
        if record is None:
            raise ProviderError(
                message=f"API key '{key_id}' not found",
                status_code=404,
                retryable=False,
                error_type="not_found_error",
            )

        analytics = self.get_analytics_summary(start=start, end=end, key_id=key_id)
        windows = self.get_usage_summary(key_id)

        quotas = {
            "requests_per_minute": {
                "limit": record.requests_per_minute,
                "used": windows["minute"]["request_count"],
                "remaining": max(0, record.requests_per_minute - windows["minute"]["request_count"]),
            },
            "tokens_per_minute": {
                "limit": record.tokens_per_minute,
                "used": windows["minute"]["total_tokens"],
                "remaining": max(0, record.tokens_per_minute - windows["minute"]["total_tokens"]),
            },
            "daily_token_limit": {
                "limit": record.daily_token_limit,
                "used": windows["day"]["total_tokens"],
                "remaining": max(0, record.daily_token_limit - windows["day"]["total_tokens"]),
            },
            "monthly_token_limit": {
                "limit": record.monthly_token_limit,
                "used": windows["month"]["total_tokens"],
                "remaining": max(0, record.monthly_token_limit - windows["month"]["total_tokens"]),
            },
        }
        return {
            "key_id": record.id,
            "name": record.name,
            "key_prefix": record.key_prefix,
            "is_active": record.is_active(now=self.now()),
            "usage_summary": {
                k: v for k, v in analytics.items() if k not in ("by_provider", "by_model", "by_key")
            },
            "by_model": analytics["by_model"],
            "quotas": quotas,
        }

    def list_request_logs(
        self,
        limit: int = 50,
        offset: int = 0,
        key_id: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        outcome: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        include_attempts: bool = False,
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Return paginated request_logs (with optional provider_attempts), never exposing prompts or keys."""
        self._ensure_initialized()
        where_sql, params = self._build_request_filters(
            start=start, end=end, key_id=key_id, provider=provider, model=model, outcome=outcome
        )
        with self._read_conn() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) FROM request_logs {where_sql}", params).fetchone()[0]
            )
            rows = conn.execute(
                f"SELECT * FROM request_logs {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params + [int(limit), int(offset)],
            ).fetchall()

            attempts_map: Dict[str, List[Dict[str, Any]]] = {}
            if include_attempts and rows:
                req_ids = [r["request_id"] for r in rows]
                placeholders = ",".join("?" for _ in req_ids)
                att_rows = conn.execute(
                    f"""
                    SELECT * FROM provider_attempts
                    WHERE request_id IN ({placeholders})
                    ORDER BY id ASC
                    """,
                    req_ids,
                ).fetchall()
                for a in att_rows:
                    attempts_map.setdefault(a["request_id"], []).append(
                        {
                            "attempt_number": int(a["attempt_number"]),
                            "provider": a["provider"],
                            "model": a["model"],
                            "is_fallback": bool(a["is_fallback"]),
                            "outcome": a["outcome"],
                            "status_code": a["status_code"],
                            "latency_ms": float(a["latency_ms"]),
                            "error_type": a["error_type"],
                            "created_at": a["created_at"],
                        }
                    )

        items: List[Dict[str, Any]] = []
        for r in rows:
            item: Dict[str, Any] = {
                "request_id": r["request_id"],
                "key_id": r["key_id"],
                "key_prefix": r["key_prefix"],
                "requested_model": r["requested_model"],
                "selected_provider": r["selected_provider"],
                "selected_model": r["selected_model"],
                "routing_strategy": r["routing_strategy"],
                "task_type": r["task_type"],
                "is_streaming": bool(r["is_streaming"]),
                "status_code": int(r["status_code"]),
                "outcome": r["outcome"],
                "latency_ms": float(r["latency_ms"]),
                "ttft_ms": r["ttft_ms"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "total_tokens": r["total_tokens"],
                "usage_source": r["usage_source"],
                "estimated_cost_usd": r["estimated_cost_usd"],
                "cost_source": r["cost_source"],
                "retry_count": int(r["retry_count"]),
                "fallback_used": bool(r["fallback_used"]),
                "error_code": r["error_code"],
                "cache_status": r["cache_status"] if "cache_status" in r.keys() else None,
                "routing_reason": r["routing_reason"] if "routing_reason" in r.keys() else None,
                "created_at": r["created_at"],
            }
            if include_attempts:
                item["attempts"] = attempts_map.get(r["request_id"], [])
            items.append(item)

        return total, items

    def get_provider_model_telemetry_stats(
        self,
        lookback_hours: int = 24,
        max_attempts: int = 2000,
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """
        Compute bounded per-(provider, model) historical stats from SQLite telemetry
        over the recent lookback window for P10 routing decisions.
        """
        self._ensure_initialized()
        cutoff_iso = _to_iso(self.now() - timedelta(hours=max(1, int(lookback_hours))))

        with self._read_conn() as conn:
            attempt_rows = conn.execute(
                """
                SELECT provider, model, outcome, latency_ms
                FROM provider_attempts
                WHERE created_at >= ? AND outcome != 'circuit_open'
                ORDER BY id DESC
                LIMIT ?
                """,
                (cutoff_iso, max(1, int(max_attempts))),
            ).fetchall()

            ttft_rows = conn.execute(
                """
                SELECT selected_provider, selected_model, ttft_ms
                FROM request_logs
                WHERE created_at >= ? AND ttft_ms IS NOT NULL
                    AND selected_provider IS NOT NULL AND selected_model IS NOT NULL
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (cutoff_iso, max(1, int(max_attempts))),
            ).fetchall()

        grouped: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}
        for row in attempt_rows:
            key = (row["provider"], row["model"])
            grouped.setdefault(key, []).append((row["outcome"], float(row["latency_ms"])))

        ttft_grouped: Dict[Tuple[str, str], List[float]] = {}
        for row in ttft_rows:
            key = (row["selected_provider"], row["selected_model"])
            ttft_grouped.setdefault(key, []).append(float(row["ttft_ms"]))

        stats: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for (prov, mod), items in grouped.items():
            count = len(items)
            successes = sum(1 for outc, _ in items if outc == "success")
            latencies = sorted(lat for _, lat in items)
            p95_idx = min(len(latencies) - 1, max(0, math.ceil(len(latencies) * 0.95) - 1))
            ttfts = ttft_grouped.get((prov, mod), [])
            stats[(prov, mod)] = {
                "sample_count": count,
                "success_count": successes,
                "success_rate": round(successes / count, 4) if count else 0.0,
                "avg_latency_ms": round(sum(latencies) / count, 3) if count else 0.0,
                "p95_latency_ms": round(latencies[p95_idx], 3) if count else 0.0,
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
            }
        return stats

    def get_schema_version(self) -> int:
        """Return highest applied schema migration version (0 if untracked)."""
        self._ensure_initialized()
        with self._read_conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations"
            ).fetchone()
            return int(row["ver"]) if row else 0

    def get_applied_migrations(self) -> List[Dict[str, Any]]:
        """Return ordered list of applied schema migrations."""
        self._ensure_initialized()
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT version, name, applied_at FROM schema_migrations ORDER BY version ASC"
            ).fetchall()
            return [
                {
                    "version": int(r["version"]),
                    "name": r["name"],
                    "applied_at": r["applied_at"],
                }
                for r in rows
            ]

    def check_health(self) -> bool:
        """Verify SQLite database connectivity and readability without holding write locks."""
        try:
            self._ensure_initialized()
            with self._read_conn() as conn:
                row = conn.execute("SELECT 1 AS ok").fetchone()
                return bool(row and row["ok"] == 1)
        except Exception:
            return False

    def checkpoint(self) -> None:
        """Flush WAL frames cleanly during graceful shutdown."""
        if not self._initialized or self._db_path == ":memory:":
            return
        with self._write_lock:
            conn = self._connect()
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()

    def backup_to(self, dest_path: str) -> Dict[str, Any]:
        """
        Perform an online WAL-safe SQLite backup using sqlite3.Connection.backup()
        and verify integrity of the resulting backup copy.
        """
        self._ensure_initialized()
        if not dest_path or dest_path == ":memory:":
            raise ValueError("Backup destination must be a valid file path")

        abs_dest = os.path.abspath(dest_path)
        parent = os.path.dirname(abs_dest)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with self._write_lock:
            src = self._connect()
            dst = sqlite3.connect(abs_dest, timeout=self._busy_timeout_ms / 1000.0)
            try:
                src.backup(dst)
                integrity_row = dst.execute("PRAGMA integrity_check").fetchone()
                integrity = str(integrity_row[0]) if integrity_row else "unknown"
            finally:
                dst.close()
                src.close()

        return {
            "source": self._db_path,
            "destination": abs_dest,
            "integrity": integrity,
            "schema_version": self.get_schema_version(),
        }


# Global SQLite API key & quota store
api_key_store = SQLiteAPIKeyStore()


def _cli_main() -> int:
    """Minimal CLI helper for SQLite online backup (python -m app.storage.sqlite backup <dest>)."""
    import argparse

    parser = argparse.ArgumentParser(description="ModelMesh SQLite maintenance utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    bkp = sub.add_parser("backup", help="Create a WAL-safe online backup of the SQLite database")
    bkp.add_argument("dest", help="Destination backup file path")
    bkp.add_argument("--db", default=DATABASE_PATH, help="Source SQLite database path")

    args = parser.parse_args()
    if args.command == "backup":
        store = SQLiteAPIKeyStore(db_path=args.db)
        result = store.backup_to(args.dest)
        print(json.dumps(result))
        return 0 if result["integrity"] == "ok" else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())

