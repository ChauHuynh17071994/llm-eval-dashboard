import asyncio

import pytest

from llm_eval.config import Suite
from llm_eval.runner import percentile, run_suite


def make_suite(**overrides):
    data = {
        "name": "tickets",
        "prompts": [
            {"id": "short", "template": "Label: {text}"},
            {"id": "long", "template": "You triage tickets. Label: {text}"},
        ],
        "models": [
            {
                "id": "good",
                "provider": "mock",
                "model": "mock-good",
                "params": {
                    "rules": [{"pattern": "refund", "response": "billing"}],
                    "default": "bug",
                },
            },
            {
                "id": "lazy",
                "provider": "mock",
                "model": "mock-lazy",
                "params": {"default": "other"},
            },
        ],
        "cases": [
            {"id": "c1", "vars": {"text": "I want a refund"}, "expected": "billing"},
            {"id": "c2", "vars": {"text": "App crashes"}, "expected": "bug"},
        ],
        "scorers": [{"type": "exact_match"}],
        "pricing": {"mock-good": {"input_per_mtok": 1.0, "output_per_mtok": 1.0}},
    }
    data.update(overrides)
    return Suite.model_validate(data)


def test_runs_full_matrix_and_summarises_per_prompt_and_model():
    result = asyncio.run(run_suite(make_suite()))
    assert len(result.results) == 2 * 2 * 2
    summary = {(s.prompt_id, s.model_id): s for s in result.summary()}
    assert summary[("short", "good")].accuracy == 1.0
    assert summary[("short", "lazy")].accuracy == 0.0
    assert summary[("short", "good")].cost_usd > 0
    assert summary[("short", "lazy")].cost_usd is None  # unpriced model is unknown, not free


def test_weighted_score_and_pass_require_all_scorers():
    suite = make_suite(
        scorers=[
            {"type": "exact_match", "weight": 3},
            {"type": "regex", "options": {"pattern": "^x"}, "weight": 1},
        ]
    )
    result = asyncio.run(run_suite(suite))
    row = next(r for r in result.results if r.model_id == "good" and r.case_id == "c1")
    assert row.score == pytest.approx(0.75)
    assert not row.passed


def test_failed_calls_are_recorded_as_errors():
    suite = make_suite(
        models=[{"id": "flaky", "provider": "mock", "model": "m", "params": {"fail_times": 5}}]
    )
    result = asyncio.run(run_suite(suite, retry_options={"max_retries": 1, "base_delay": 0}))
    assert all(r.error and not r.passed and r.attempts == 2 for r in result.results)
    assert result.summary()[0].errors == 2


def test_concurrency_limit_is_respected():
    active = 0
    peak = 0

    class Probe:
        async def complete(self, request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            from llm_eval.providers import Completion

            return Completion("bug", 1, 1)

    suite = make_suite(concurrency=2)
    asyncio.run(run_suite(suite, providers={"good": Probe(), "lazy": Probe()}))
    assert peak == 2


def test_judge_scorer_uses_configured_judge_model():
    suite = make_suite(
        judge={
            "id": "judge",
            "provider": "mock",
            "model": "j",
            "params": {"default": '{"score": 5}'},
        },
        scorers=[{"type": "llm_judge", "options": {"rubric": "Is it a valid label?"}}],
    )
    result = asyncio.run(run_suite(suite))
    assert all(r.passed and r.score == 1.0 for r in result.results)


def test_percentile_interpolates():
    assert percentile([], 50) == 0.0
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == pytest.approx(9.55)
