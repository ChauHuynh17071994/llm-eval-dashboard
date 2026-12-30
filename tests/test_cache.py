import asyncio

from conftest import make_suite

from llm_eval.cache import ResponseCache, cache_key
from llm_eval.providers import Completion, CompletionRequest
from llm_eval.runner import run_suite


def _request(**overrides):
    fields = {"model": "m", "prompt": "Label: x", "system": None, "case_id": "c1"}
    fields.update(overrides)
    return CompletionRequest(**fields)


def test_key_is_stable_and_sensitive_to_every_input():
    base = cache_key("mock", {"default": "a"}, _request())
    assert base == cache_key("mock", {"default": "a"}, _request())
    variants = [
        cache_key("anthropic", {"default": "a"}, _request()),
        cache_key("mock", {"default": "b"}, _request()),
        cache_key("mock", {"default": "a"}, _request(model="other")),
        cache_key("mock", {"default": "a"}, _request(prompt="Label: y")),
        cache_key("mock", {"default": "a"}, _request(system="be brief")),
        cache_key("mock", {"default": "a"}, _request(temperature=0.5)),
        cache_key("mock", {"default": "a"}, _request(max_tokens=10)),
        cache_key("mock", {"default": "a"}, _request(case_id="c2")),
    ]
    assert base not in variants
    assert len(set(variants)) == len(variants)


def test_get_put_round_trip_and_counters(tmp_path):
    cache = ResponseCache(tmp_path / "cache.db")
    assert cache.get("k") is None
    cache.put("k", Completion("billing", 12, 1), 250.0)
    hit = cache.get("k")
    assert hit is not None and hit.completion == Completion("billing", 12, 1)
    assert hit.latency_ms == 250.0
    assert (cache.hits, cache.misses, len(cache)) == (1, 1, 1)


def test_second_run_is_served_from_cache_with_identical_results(tmp_path):
    suite = make_suite()
    first = asyncio.run(run_suite(suite, cache=ResponseCache(tmp_path / "c.db")))
    cache = ResponseCache(tmp_path / "c.db")
    second = asyncio.run(run_suite(suite, cache=cache))
    assert not any(r.cached for r in first.results)
    assert all(r.cached and r.attempts == 0 for r in second.results)
    assert cache.hits == len(second.results) and cache.misses == 0
    assert [(r.output, r.passed, r.cost_usd) for r in first.results] == [
        (r.output, r.passed, r.cost_usd) for r in second.results
    ]


def test_failed_calls_are_not_cached(tmp_path):
    suite = make_suite(
        models=[{"id": "flaky", "provider": "mock", "model": "m", "params": {"fail_times": 5}}]
    )
    cache = ResponseCache(tmp_path / "c.db")
    asyncio.run(run_suite(suite, retry_options={"max_retries": 0}, cache=cache))
    assert len(cache) == 0
