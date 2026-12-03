"""Latency measurement and retries with exponential backoff around a provider call."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .providers import Completion, CompletionRequest, Provider, ProviderError


@dataclass(frozen=True)
class CallResult:
    completion: Completion | None
    latency_ms: float
    """Wall time of the last attempt (the successful one, if any)."""
    attempts: int
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.completion is not None


def backoff_delay(attempt: int, base_delay: float, max_delay: float) -> float:
    """Delay before retry number ``attempt`` (1-based): base * 2^(attempt-1), capped."""
    return min(max_delay, base_delay * 2 ** (attempt - 1))


async def call_with_retries(
    provider: Provider,
    request: CompletionRequest,
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    clock: Callable[[], float] = time.perf_counter,
) -> CallResult:
    """Call the provider, retrying retryable ``ProviderError``s. Never raises provider errors."""
    attempt = 0
    while True:
        attempt += 1
        start = clock()
        try:
            completion = await provider.complete(request)
        except ProviderError as exc:
            latency_ms = (clock() - start) * 1000
            if exc.retryable and attempt <= max_retries:
                await sleep(backoff_delay(attempt, base_delay, max_delay))
                continue
            return CallResult(None, latency_ms, attempt, str(exc))
        return CallResult(completion, (clock() - start) * 1000, attempt)
