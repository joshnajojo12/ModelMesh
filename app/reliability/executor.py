"""Reliability executor that coordinates retries, circuit breakers, fallbacks, deadlines, and attempt telemetry."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Awaitable, Callable, List, Optional, TypeVar

from app.errors import ProviderError
from app.providers.base import Provider
from app.providers.registry import ProviderRegistry
from app.reliability import config as reliability_config
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.reliability.config import (
    RELIABILITY_ENABLED,
    REQUEST_DEADLINE_SECONDS,
)
from app.reliability.fallback import create_fallback_manager
from app.reliability.retry import RetryAttempt, RetryPolicy, default_retry_policy
from app.routing.engine import RouterEngine
from app.routing.models import RoutingDecision
from app.telemetry.metrics import metrics_registry

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AttemptRecord:
    """Telemetry record for a single upstream provider attempt."""

    attempt_number: int
    provider: str
    model: str
    is_fallback: bool
    outcome: str  # "success" | "error" | "timeout" | "cancelled" | "circuit_open"
    status_code: Optional[int]
    latency_ms: float
    error_type: Optional[str] = None
    created_at: str = field(default_factory=_utc_iso)

    def to_dict(self) -> dict:
        return {
            "attempt_number": self.attempt_number,
            "provider": self.provider,
            "model": self.model,
            "is_fallback": self.is_fallback,
            "outcome": self.outcome,
            "status_code": self.status_code,
            "latency_ms": round(self.latency_ms, 3),
            "error_type": self.error_type,
            "created_at": self.created_at,
        }


@dataclass
class ExecutionTrace:
    """Execution summary populated across routing, retries, fallback, and streaming."""

    selected_provider: Optional[str] = None
    selected_model: Optional[str] = None
    routing_strategy: Optional[str] = None
    task_type: Optional[str] = None
    retry_count: int = 0
    fallback_used: bool = False
    ttft_ms: Optional[float] = None
    attempts: List[AttemptRecord] = field(default_factory=list)


@dataclass
class ReliabilityEvent:
    """Structured reliability event for logging."""
    event_type: str  # "retry", "circuit_state_change", "fallback", "deadline_exceeded"
    request_id: str
    provider: str
    model: str
    attempt: Optional[int] = None
    reason: Optional[str] = None
    duration_ms: Optional[float] = None
    circuit_state: Optional[str] = None


@dataclass
class ExecutionResult:
    """Result of a reliability-wrapped execution."""
    result: T
    events: list
    total_attempts: int
    total_duration_ms: float
    fallback_attempts: int = 0


def _with_model(request, model: str):
    """Return request with selected model without mutating the caller's instance."""
    if getattr(request, "model", None) == model:
        return request
    return request.model_copy(update={"model": model})


def _classify_attempt_error(error: BaseException) -> tuple[str, Optional[int], str]:
    if isinstance(error, asyncio.CancelledError):
        return "cancelled", 499, "cancelled"
    if isinstance(error, asyncio.TimeoutError):
        return "timeout", 504, "timeout"
    if isinstance(error, ProviderError):
        outcome = "timeout" if error.status_code == 504 else "error"
        return outcome, error.status_code, error.error_type
    return "error", 500, type(error).__name__


class ReliabilityExecutor:
    """
    Single authoritative coordinator for retries, circuit breakers, fallbacks, and deadlines.

    - RetryPolicy bounds attempts per provider target.
    - CircuitBreaker records one outcome per exhausted logical provider execution.
    - FallbackManager selects deduplicated alternative targets without re-running failed targets.
    - Monotonic deadline bounds the full logical execution (routing, attempts, retries, fallbacks).
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        router_engine: RouterEngine,
    ):
        self._registry = registry
        self._router = router_engine
        self._request_counter = 0

        if not RELIABILITY_ENABLED:
            self._enabled = False
            self._fallback_manager = None
            return

        self._enabled = True
        self._fallback_manager = create_fallback_manager(registry, router_engine)

    def _generate_request_id(self) -> str:
        """Generate a unique request ID."""
        self._request_counter += 1
        return f"req-{int(time.monotonic() * 1000)}-{self._request_counter}"

    def _get_retry_policy(self) -> RetryPolicy:
        """Build RetryPolicy from current config if modified, else use default_retry_policy."""
        if (
            reliability_config.MAX_RETRY_ATTEMPTS == default_retry_policy.max_attempts
            and reliability_config.INITIAL_RETRY_DELAY_SECONDS == default_retry_policy.initial_delay
            and reliability_config.MAX_RETRY_DELAY_SECONDS == default_retry_policy.max_delay
            and reliability_config.RETRY_JITTER == default_retry_policy.jitter
        ):
            return default_retry_policy
        return RetryPolicy(
            max_attempts=reliability_config.MAX_RETRY_ATTEMPTS,
            initial_delay=reliability_config.INITIAL_RETRY_DELAY_SECONDS,
            max_delay=reliability_config.MAX_RETRY_DELAY_SECONDS,
            jitter=reliability_config.RETRY_JITTER,
        )

    def _log_event(self, event: ReliabilityEvent) -> None:
        """Log a structured reliability event without prompt content or secrets."""
        log_data = {
            "event_type": event.event_type,
            "request_id": event.request_id,
            "provider": event.provider,
            "model": event.model,
        }
        if event.attempt is not None:
            log_data["attempt"] = event.attempt
        if event.reason:
            log_data["reason"] = event.reason
        if event.duration_ms is not None:
            log_data["duration_ms"] = round(event.duration_ms, 2)
        if event.circuit_state:
            log_data["circuit_state"] = event.circuit_state

        if event.event_type == "retry":
            logger.warning(f"Retry: {log_data}")
        elif event.event_type == "circuit_state_change":
            logger.warning(f"Circuit breaker: {log_data}")
        elif event.event_type == "fallback":
            logger.info(f"Fallback: {log_data}")
        elif event.event_type == "deadline_exceeded":
            logger.error(f"Deadline exceeded: {log_data}")
        else:
            logger.info(f"Reliability: {log_data}")

    def _record_deadline_event(
        self,
        start_time: float,
        deadline_seconds: float,
        request_id: str,
        provider: str,
        model: str,
        events: list,
    ) -> ProviderError:
        elapsed = time.monotonic() - start_time
        event = ReliabilityEvent(
            event_type="deadline_exceeded",
            request_id=request_id,
            provider=provider,
            model=model,
            reason=f"Request deadline of {deadline_seconds}s exceeded after {elapsed:.2f}s",
            duration_ms=elapsed * 1000,
        )
        events.append(event)
        self._log_event(event)
        return ProviderError(
            message=f"Request deadline exceeded ({deadline_seconds}s)",
            status_code=504,
            retryable=False,
            error_type="api_error",
        )

    def _is_deadline_error(self, error: BaseException, deadline: float) -> bool:
        return (
            isinstance(error, ProviderError)
            and error.status_code == 504
            and "deadline" in error.message.lower()
        ) or time.monotonic() >= deadline

    @staticmethod
    def _init_trace(trace: Optional[ExecutionTrace], decision: RoutingDecision) -> ExecutionTrace:
        t = trace if trace is not None else ExecutionTrace()
        t.selected_provider = decision.selected_provider
        t.selected_model = decision.selected_model
        t.routing_strategy = decision.routing_strategy
        t.task_type = decision.task_category
        return t

    @staticmethod
    def _record_attempt(
        trace: ExecutionTrace,
        provider: str,
        model: str,
        is_fallback: bool,
        outcome: str,
        status_code: Optional[int],
        latency_ms: float,
        error_type: Optional[str] = None,
    ) -> AttemptRecord:
        record = AttemptRecord(
            attempt_number=len(trace.attempts) + 1,
            provider=provider,
            model=model,
            is_fallback=is_fallback,
            outcome=outcome,
            status_code=status_code,
            latency_ms=latency_ms,
            error_type=error_type,
        )
        trace.attempts.append(record)
        metrics_registry.record_provider_attempt(
            provider=provider,
            model=model,
            outcome=outcome,
            duration_seconds=latency_ms / 1000.0,
        )
        return record

    async def execute(
        self,
        request,
        execute_func: Callable[..., Awaitable[T]],
        routing_decision: Optional[RoutingDecision] = None,
        execution_trace: Optional[ExecutionTrace] = None,
    ) -> T:
        """Execute a non-streaming request with retries, circuit breakers, fallback, and deadline."""
        if routing_decision is None:
            provider, decision = self._router.resolve(request)
        else:
            decision = routing_decision
            provider = self._registry.get_provider(decision.selected_provider)

        trace = self._init_trace(execution_trace, decision)

        if not self._enabled:
            att_start = time.monotonic()
            try:
                res = await execute_func(
                    provider,
                    decision.selected_model,
                    _with_model(request, decision.selected_model),
                )
                self._record_attempt(
                    trace, provider.name, decision.selected_model, False,
                    "success", 200, (time.monotonic() - att_start) * 1000,
                )
                return res
            except BaseException as e:
                outcome, sc, et = _classify_attempt_error(e)
                self._record_attempt(
                    trace, provider.name, decision.selected_model, False,
                    outcome, sc, (time.monotonic() - att_start) * 1000, et,
                )
                raise

        request_id = self._generate_request_id()
        deadline_seconds = REQUEST_DEADLINE_SECONDS
        start_time = time.monotonic()
        deadline = start_time + deadline_seconds
        events: list[ReliabilityEvent] = []
        retry_policy = self._get_retry_policy()

        primary_provider_name = decision.selected_provider
        primary_model = decision.selected_model

        if time.monotonic() >= deadline:
            raise self._record_deadline_event(
                start_time, deadline_seconds, request_id, primary_provider_name, primary_model, events
            )

        async def run_target_with_retry(
            target_provider: Provider,
            target_model: str,
            is_fallback: bool,
        ) -> T:
            scoped_req = _with_model(request, target_model)

            async def timed_attempt(p: Provider, m: str, req) -> T:
                att_start = time.monotonic()
                try:
                    res = await execute_func(p, m, req)
                    self._record_attempt(
                        trace, p.name, m, is_fallback,
                        "success", 200, (time.monotonic() - att_start) * 1000,
                    )
                    return res
                except BaseException as err:
                    outcome, sc, et = _classify_attempt_error(err)
                    self._record_attempt(
                        trace, p.name, m, is_fallback,
                        outcome, sc, (time.monotonic() - att_start) * 1000, et,
                    )
                    raise

            async def on_retry(attempt: RetryAttempt):
                trace.retry_count += 1
                metrics_registry.record_retry(target_provider.name, target_model)
                event = ReliabilityEvent(
                    event_type="retry",
                    request_id=request_id,
                    provider=target_provider.name,
                    model=target_model,
                    attempt=attempt.attempt,
                    reason=str(attempt.error),
                )
                events.append(event)
                self._log_event(event)

            def on_deadline():
                self._record_deadline_event(
                    start_time, deadline_seconds, request_id, target_provider.name, target_model, events
                )

            return await retry_policy.execute(
                timed_attempt,
                target_provider,
                target_model,
                scoped_req,
                provider=target_provider.name,
                model=target_model,
                on_retry=on_retry,
                deadline=deadline,
                on_deadline_exceeded=on_deadline,
            )

        fallback_manager = create_fallback_manager(self._registry, self._router)
        last_error: Optional[Exception] = None
        tried_providers: set[str] = set()

        # Primary provider attempt
        primary_breaker = await circuit_breaker_registry.get_breaker(primary_provider_name)
        if await primary_breaker.acquire_permission():
            tried_providers.add(primary_provider_name)
            try:
                result = await run_target_with_retry(provider, primary_model, is_fallback=False)
                await primary_breaker.record_success()
                return result
            except asyncio.CancelledError:
                await primary_breaker.release_probe()
                raise
            except Exception as e:
                await primary_breaker.record_failure(e)
                last_error = e
                if self._is_deadline_error(e, deadline):
                    if isinstance(e, ProviderError) and e.status_code == 504 and "deadline" in e.message.lower():
                        raise ProviderError(
                            message=f"Request deadline exceeded ({deadline_seconds}s)",
                            status_code=504,
                            retryable=False,
                            error_type="api_error",
                        ) from e
                    raise self._record_deadline_event(
                        start_time, deadline_seconds, request_id, primary_provider_name, primary_model, events
                    ) from e
                if not fallback_manager.is_fallback_allowed(request, e):
                    raise
        else:
            tried_providers.add(primary_provider_name)
            self._record_attempt(
                trace, primary_provider_name, primary_model, False,
                "circuit_open", 503, 0.0, "circuit_breaker_open",
            )
            last_error = ProviderError(
                message=f"Provider {primary_provider_name} is currently unavailable (circuit breaker open)",
                status_code=503,
                retryable=True,
                error_type="api_error",
            )
            logger.warning(f"Circuit breaker OPEN for {primary_provider_name}, attempting fallback")
            if not fallback_manager.is_fallback_allowed(request, last_error):
                raise ProviderError(
                    message=last_error.message,
                    status_code=503,
                    retryable=False,
                    error_type="api_error",
                )

        # Fallback chain
        candidates = fallback_manager.get_fallback_candidates(
            failed_provider=primary_provider_name,
            failed_model=primary_model,
            request=request,
            exclude=tried_providers,
        )

        fallback_attempts_made = 0
        prev_provider = primary_provider_name
        for cand_provider_name, cand_model in candidates:
            if fallback_attempts_made >= fallback_manager._max_fallback_attempts:
                break
            if cand_provider_name in tried_providers:
                continue
            if time.monotonic() >= deadline:
                raise self._record_deadline_event(
                    start_time, deadline_seconds, request_id, cand_provider_name, cand_model, events
                )

            cand_breaker = await circuit_breaker_registry.get_breaker(cand_provider_name)
            if not await cand_breaker.acquire_permission():
                tried_providers.add(cand_provider_name)
                self._record_attempt(
                    trace, cand_provider_name, cand_model, True,
                    "circuit_open", 503, 0.0, "circuit_breaker_open",
                )
                logger.warning(f"Skipping fallback {cand_provider_name}: circuit breaker OPEN")
                continue

            tried_providers.add(cand_provider_name)
            fallback_attempts_made += 1
            trace.fallback_used = True
            trace.selected_provider = cand_provider_name
            trace.selected_model = cand_model
            metrics_registry.record_fallback(prev_provider, cand_provider_name)
            prev_provider = cand_provider_name
            cand_provider = self._registry.get_provider(cand_provider_name)

            fb_event = ReliabilityEvent(
                event_type="fallback",
                request_id=request_id,
                provider=cand_provider_name,
                model=cand_model,
                attempt=fallback_attempts_made,
                reason=str(last_error),
            )
            events.append(fb_event)
            self._log_event(fb_event)

            try:
                result = await run_target_with_retry(cand_provider, cand_model, is_fallback=True)
                await cand_breaker.record_success()
                return result
            except asyncio.CancelledError:
                await cand_breaker.release_probe()
                raise
            except Exception as e:
                await cand_breaker.record_failure(e)
                last_error = e
                if self._is_deadline_error(e, deadline):
                    if isinstance(e, ProviderError) and e.status_code == 504 and "deadline" in e.message.lower():
                        raise ProviderError(
                            message=f"Request deadline exceeded ({deadline_seconds}s)",
                            status_code=504,
                            retryable=False,
                            error_type="api_error",
                        ) from e
                    raise self._record_deadline_event(
                        start_time, deadline_seconds, request_id, cand_provider_name, cand_model, events
                    ) from e

        assert last_error is not None
        raise last_error

    async def execute_streaming(
        self,
        request,
        execute_stream_func: Callable[..., AsyncGenerator],
        routing_decision: Optional[RoutingDecision] = None,
        execution_trace: Optional[ExecutionTrace] = None,
    ) -> AsyncGenerator:
        """
        Execute a streaming request with pre-commit retry/fallback, deadline enforcement, and attempt telemetry.
        """
        if routing_decision is None:
            provider, decision = self._router.resolve(request)
        else:
            decision = routing_decision
            provider = self._registry.get_provider(decision.selected_provider)

        trace = self._init_trace(execution_trace, decision)

        if not self._enabled:
            start_disabled = time.monotonic()

            async def _disabled_stream():
                att_start = time.monotonic()
                first = True
                gen = execute_stream_func(
                    provider,
                    decision.selected_model,
                    _with_model(request, decision.selected_model),
                )
                try:
                    async for chunk in gen:
                        if first:
                            trace.ttft_ms = round((time.monotonic() - start_disabled) * 1000, 3)
                            metrics_registry.record_streaming_ttft(
                                provider.name, decision.selected_model, trace.ttft_ms / 1000.0
                            )
                            first = False
                        yield chunk
                    self._record_attempt(
                        trace, provider.name, decision.selected_model, False,
                        "success", 200, (time.monotonic() - att_start) * 1000,
                    )
                except BaseException as err:
                    outcome, sc, et = _classify_attempt_error(err)
                    self._record_attempt(
                        trace, provider.name, decision.selected_model, False,
                        outcome, sc, (time.monotonic() - att_start) * 1000, et,
                    )
                    raise
                finally:
                    await gen.aclose()

            return _disabled_stream()

        request_id = self._generate_request_id()
        deadline_seconds = REQUEST_DEADLINE_SECONDS
        start_time = time.monotonic()
        deadline = start_time + deadline_seconds
        events: list[ReliabilityEvent] = []
        retry_policy = self._get_retry_policy()

        primary_provider_name = decision.selected_provider
        primary_model = decision.selected_model
        fallback_manager = create_fallback_manager(self._registry, self._router)

        primary_breaker = await circuit_breaker_registry.get_breaker(primary_provider_name)
        primary_permitted = await primary_breaker.acquire_permission()

        if not primary_permitted:
            self._record_attempt(
                trace, primary_provider_name, primary_model, False,
                "circuit_open", 503, 0.0, "circuit_breaker_open",
            )
            open_err = ProviderError(
                message=f"Provider {primary_provider_name} is currently unavailable (circuit breaker open)",
                status_code=503,
                retryable=True,
                error_type="api_error",
            )
            if not fallback_manager.is_fallback_allowed(request, open_err):
                raise ProviderError(
                    message=open_err.message,
                    status_code=503,
                    retryable=False,
                    error_type="api_error",
                )
            candidates = fallback_manager.get_fallback_candidates(
                failed_provider=primary_provider_name,
                failed_model=primary_model,
                request=request,
                exclude={primary_provider_name},
            )
            if not candidates:
                raise ProviderError(
                    message=open_err.message,
                    status_code=503,
                    retryable=False,
                    error_type="api_error",
                )

        async def _close_gen(gen: Optional[AsyncGenerator]) -> None:
            if gen is not None:
                try:
                    await gen.aclose()
                except Exception:
                    pass

        async def _stream_lifecycle() -> AsyncGenerator:
            tried_providers: set[str] = set()
            last_error: Optional[Exception] = None
            committed_gen: Optional[AsyncGenerator] = None
            committed_breaker = None
            committed_provider_name = primary_provider_name
            committed_model = primary_model
            committed_is_fallback = False
            committed_att_start = start_time
            probe_active = False

            async def _attempt_provider_first_chunk(
                cand_provider: Provider,
                cand_model: str,
                cand_breaker,
                is_fallback: bool,
                already_acquired: bool = False,
            ) -> tuple[Optional[AsyncGenerator], Any, bool, float]:
                nonlocal probe_active
                permitted = already_acquired or await cand_breaker.acquire_permission()
                if not permitted:
                    return None, None, False, time.monotonic()

                probe_active = True
                scoped_req = _with_model(request, cand_model)
                provider_last_err: Optional[Exception] = None

                for attempt in range(retry_policy.max_attempts):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        await cand_breaker.release_probe()
                        probe_active = False
                        raise self._record_deadline_event(
                            start_time, deadline_seconds, request_id, cand_provider.name, cand_model, events
                        )

                    upstream_gen: Optional[AsyncGenerator] = None
                    att_start = time.monotonic()
                    try:
                        upstream_gen = execute_stream_func(cand_provider, cand_model, scoped_req)
                        first = await asyncio.wait_for(upstream_gen.__anext__(), timeout=remaining)
                        trace.ttft_ms = round((time.monotonic() - start_time) * 1000, 3)
                        metrics_registry.record_streaming_ttft(
                            cand_provider.name, cand_model, trace.ttft_ms / 1000.0
                        )
                        return upstream_gen, first, True, att_start
                    except StopAsyncIteration:
                        await _close_gen(upstream_gen)
                        await cand_breaker.record_success()
                        probe_active = False
                        self._record_attempt(
                            trace, cand_provider.name, cand_model, is_fallback,
                            "success", 200, (time.monotonic() - att_start) * 1000,
                        )
                        return None, None, True, att_start
                    except asyncio.CancelledError:
                        await _close_gen(upstream_gen)
                        await cand_breaker.release_probe()
                        probe_active = False
                        self._record_attempt(
                            trace, cand_provider.name, cand_model, is_fallback,
                            "cancelled", 499, (time.monotonic() - att_start) * 1000, "cancelled",
                        )
                        raise
                    except asyncio.TimeoutError as e:
                        await _close_gen(upstream_gen)
                        self._record_attempt(
                            trace, cand_provider.name, cand_model, is_fallback,
                            "timeout", 504, (time.monotonic() - att_start) * 1000, "timeout",
                        )
                        if time.monotonic() >= deadline:
                            err = self._record_deadline_event(
                                start_time, deadline_seconds, request_id, cand_provider.name, cand_model, events
                            )
                            await cand_breaker.record_failure(err)
                            probe_active = False
                            raise err from e
                        provider_last_err = e
                    except Exception as e:
                        await _close_gen(upstream_gen)
                        outcome, sc, et = _classify_attempt_error(e)
                        self._record_attempt(
                            trace, cand_provider.name, cand_model, is_fallback,
                            outcome, sc, (time.monotonic() - att_start) * 1000, et,
                        )
                        provider_last_err = e

                    if attempt == retry_policy.max_attempts - 1 or not retry_policy.is_retryable(provider_last_err):
                        break

                    delay = retry_policy._compute_retry_delay(provider_last_err, attempt)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or delay >= remaining:
                        err = self._record_deadline_event(
                            start_time, deadline_seconds, request_id, cand_provider.name, cand_model, events
                        )
                        await cand_breaker.record_failure(err)
                        probe_active = False
                        raise err from provider_last_err

                    trace.retry_count += 1
                    metrics_registry.record_retry(cand_provider.name, cand_model)
                    retry_event = ReliabilityEvent(
                        event_type="retry",
                        request_id=request_id,
                        provider=cand_provider.name,
                        model=cand_model,
                        attempt=attempt + 1,
                        reason=str(provider_last_err),
                    )
                    events.append(retry_event)
                    self._log_event(retry_event)

                    if delay > 0:
                        try:
                            await asyncio.sleep(delay)
                        except asyncio.CancelledError:
                            await cand_breaker.release_probe()
                            probe_active = False
                            raise

                await cand_breaker.record_failure(provider_last_err)
                probe_active = False
                raise provider_last_err

            first_chunk = None
            stream_empty = False

            try:
                tried_providers.add(primary_provider_name)
                if primary_permitted:
                    try:
                        committed_gen, first_chunk, reached, committed_att_start = await _attempt_provider_first_chunk(
                            provider, primary_model, primary_breaker, is_fallback=False, already_acquired=True
                        )
                        committed_breaker = primary_breaker
                        if reached and committed_gen is None:
                            stream_empty = True
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        last_error = e
                        if self._is_deadline_error(e, deadline):
                            raise
                        if not fallback_manager.is_fallback_allowed(request, e):
                            raise
                else:
                    last_error = ProviderError(
                        message=f"Provider {primary_provider_name} is currently unavailable (circuit breaker open)",
                        status_code=503,
                        retryable=True,
                        error_type="api_error",
                    )

                if committed_gen is None and not stream_empty:
                    candidates = fallback_manager.get_fallback_candidates(
                        failed_provider=primary_provider_name,
                        failed_model=primary_model,
                        request=request,
                        exclude=tried_providers,
                    )
                    fallback_attempts_made = 0
                    prev_provider = primary_provider_name
                    for cand_provider_name, cand_model in candidates:
                        if fallback_attempts_made >= fallback_manager._max_fallback_attempts:
                            break
                        if cand_provider_name in tried_providers:
                            continue

                        tried_providers.add(cand_provider_name)
                        cand_breaker = await circuit_breaker_registry.get_breaker(cand_provider_name)
                        if not await cand_breaker.acquire_permission():
                            self._record_attempt(
                                trace, cand_provider_name, cand_model, True,
                                "circuit_open", 503, 0.0, "circuit_breaker_open",
                            )
                            logger.warning(f"Skipping streaming fallback {cand_provider_name}: circuit breaker OPEN")
                            continue

                        fallback_attempts_made += 1
                        trace.fallback_used = True
                        trace.selected_provider = cand_provider_name
                        trace.selected_model = cand_model
                        metrics_registry.record_fallback(prev_provider, cand_provider_name)
                        prev_provider = cand_provider_name
                        cand_provider = self._registry.get_provider(cand_provider_name)

                        fb_event = ReliabilityEvent(
                            event_type="fallback",
                            request_id=request_id,
                            provider=cand_provider_name,
                            model=cand_model,
                            attempt=fallback_attempts_made,
                            reason=str(last_error),
                        )
                        events.append(fb_event)
                        self._log_event(fb_event)

                        try:
                            committed_gen, first_chunk, reached, committed_att_start = await _attempt_provider_first_chunk(
                                cand_provider, cand_model, cand_breaker, is_fallback=True, already_acquired=True
                            )
                            committed_breaker = cand_breaker
                            committed_provider_name = cand_provider_name
                            committed_model = cand_model
                            committed_is_fallback = True
                            if reached and committed_gen is None:
                                stream_empty = True
                            break
                        except asyncio.CancelledError:
                            raise
                        except Exception as e:
                            last_error = e
                            if self._is_deadline_error(e, deadline):
                                raise

                    if committed_gen is None and not stream_empty:
                        assert last_error is not None
                        raise last_error

                if stream_empty:
                    return

                # Output commitment point: yield first_chunk once, then stream remaining chunks
                yield first_chunk

                completed_normally = False
                try:
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            err = self._record_deadline_event(
                                start_time, deadline_seconds, request_id,
                                committed_provider_name, committed_model, events,
                            )
                            await committed_breaker.record_failure(err)
                            probe_active = False
                            self._record_attempt(
                                trace, committed_provider_name, committed_model, committed_is_fallback,
                                "timeout", 504, (time.monotonic() - committed_att_start) * 1000, "timeout",
                            )
                            raise err
                        try:
                            chunk = await asyncio.wait_for(committed_gen.__anext__(), timeout=remaining)
                        except StopAsyncIteration:
                            completed_normally = True
                            break
                        except asyncio.TimeoutError as e:
                            err = self._record_deadline_event(
                                start_time, deadline_seconds, request_id,
                                committed_provider_name, committed_model, events,
                            )
                            await committed_breaker.record_failure(err)
                            probe_active = False
                            self._record_attempt(
                                trace, committed_provider_name, committed_model, committed_is_fallback,
                                "timeout", 504, (time.monotonic() - committed_att_start) * 1000, "timeout",
                            )
                            raise err from e
                        yield chunk

                    if completed_normally:
                        await committed_breaker.record_success()
                        probe_active = False
                        self._record_attempt(
                            trace, committed_provider_name, committed_model, committed_is_fallback,
                            "success", 200, (time.monotonic() - committed_att_start) * 1000,
                        )
                except (asyncio.CancelledError, GeneratorExit):
                    if probe_active and committed_breaker is not None:
                        await committed_breaker.release_probe()
                        probe_active = False
                    self._record_attempt(
                        trace, committed_provider_name, committed_model, committed_is_fallback,
                        "cancelled", 499, (time.monotonic() - committed_att_start) * 1000, "cancelled",
                    )
                    raise
                except Exception as e:
                    if probe_active and committed_breaker is not None:
                        await committed_breaker.record_failure(e)
                        probe_active = False
                        outcome, sc, et = _classify_attempt_error(e)
                        self._record_attempt(
                            trace, committed_provider_name, committed_model, committed_is_fallback,
                            outcome, sc, (time.monotonic() - committed_att_start) * 1000, et,
                        )
                    raise
            finally:
                await _close_gen(committed_gen)
                if probe_active and committed_breaker is not None:
                    await committed_breaker.release_probe()

        return _stream_lifecycle()


def create_reliability_executor(
    registry: "ProviderRegistry",
    router_engine: "RouterEngine",
) -> ReliabilityExecutor:
    """Create a reliability executor with current configuration."""
    return ReliabilityExecutor(registry, router_engine)
