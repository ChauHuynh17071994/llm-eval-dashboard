import asyncio
import itertools

import pytest

from llm_eval.calls import backoff_delay, call_with_retries
from llm_eval.providers import CompletionRequest, MockProvider, ProviderError


class FailingProvider:
    def __init__(self, retryable):
        self.retryable = retryable
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        raise ProviderError("nope", retryable=self.retryable)


def run(coro):
    return asyncio.run(coro)


def test_backoff_is_exponential_and_capped():
    assert [backoff_delay(n, 0.5, 3.0) for n in (1, 2, 3, 4)] == [0.5, 1.0, 2.0, 3.0]


def test_retries_transient_failures_then_succeeds():
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    provider = MockProvider({"default": "ok", "fail_times": 2})
    result = run(
        call_with_retries(provider, CompletionRequest("m", "p", case_id="c1"), sleep=fake_sleep)
    )
    assert result.ok and result.completion.text == "ok"
    assert result.attempts == 3
    assert sleeps == [0.5, 1.0]


def test_gives_up_after_max_retries_without_raising():
    async def fake_sleep(_):
        return None

    provider = FailingProvider(retryable=True)
    result = run(
        call_with_retries(provider, CompletionRequest("m", "p"), max_retries=2, sleep=fake_sleep)
    )
    assert not result.ok
    assert result.attempts == provider.calls == 3
    assert "nope" in result.error


def test_non_retryable_error_is_not_retried():
    provider = FailingProvider(retryable=False)
    result = run(call_with_retries(provider, CompletionRequest("m", "p")))
    assert result.attempts == provider.calls == 1


def test_latency_is_measured_with_the_clock():
    ticks = itertools.count(start=10.0, step=0.25)
    result = run(
        call_with_retries(
            MockProvider({"default": "x"}), CompletionRequest("m", "p"), clock=lambda: next(ticks)
        )
    )
    assert result.latency_ms == pytest.approx(250.0)


def test_mock_latency_is_real_wall_time():
    result = run(call_with_retries(MockProvider({"latency_ms": 20}), CompletionRequest("m", "p")))
    assert result.latency_ms >= 15
