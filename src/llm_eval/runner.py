"""Run a suite: every prompt x model x case, with a concurrency limit."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .cache import ResponseCache, cache_key
from .calls import CallResult, call_with_retries
from .config import Case, ModelSpec, PromptSpec, Suite
from .cost import completion_cost, total_cost
from .judge import llm_judge
from .providers import CompletionRequest, Provider, get_provider
from .scorers import Score, get_scorer
from .stats import wilson_interval


@dataclass
class CaseResult:
    prompt_id: str
    model_id: str
    case_id: str
    output: str
    error: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    latency_ms: float
    attempts: int
    scores: list[Score] = field(default_factory=list)
    score: float = 0.0
    """Weighted mean of scorer values."""
    passed: bool = False
    """True when the call succeeded and every scorer passed."""
    rendered_prompt: str = ""
    """System and user prompt as sent, for drilldown."""
    prompt_hash: str = ""
    """Content hash of the prompt template (see ``PromptSpec.content_hash``)."""
    tags: list[str] = field(default_factory=list)
    """The case's tags, for slicing results (e.g. ``report --by-tag``)."""
    cached: bool = False
    """True when the completion came from the response cache instead of the provider."""


@dataclass
class GroupSummary:
    prompt_id: str
    model_id: str
    cases: int
    passed: int
    accuracy: float
    mean_score: float
    cost_usd: float | None
    p50_latency_ms: float
    p95_latency_ms: float
    errors: int
    ci_low: float = 0.0
    ci_high: float = 1.0
    """Wilson 95% confidence interval for ``accuracy``."""


@dataclass
class RunResult:
    suite: str
    started_at: str
    results: list[CaseResult]

    def summary(self) -> list[GroupSummary]:
        groups: dict[tuple[str, str], list[CaseResult]] = {}
        for r in self.results:
            groups.setdefault((r.prompt_id, r.model_id), []).append(r)
        out = []
        for (prompt_id, model_id), rows in groups.items():
            latencies = [r.latency_ms for r in rows]
            passed = sum(r.passed for r in rows)
            ci = wilson_interval(passed, len(rows))
            out.append(
                GroupSummary(
                    prompt_id=prompt_id,
                    model_id=model_id,
                    cases=len(rows),
                    passed=passed,
                    accuracy=passed / len(rows),
                    mean_score=sum(r.score for r in rows) / len(rows),
                    cost_usd=total_cost([r.cost_usd for r in rows]),
                    p50_latency_ms=percentile(latencies, 50),
                    p95_latency_ms=percentile(latencies, 95),
                    errors=sum(r.error is not None for r in rows),
                    ci_low=ci[0],
                    ci_high=ci[1],
                )
            )
        return out


def percentile(values: list[float], pct: float) -> float:
    """Percentile with linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


async def _score(
    suite: Suite,
    case: Case,
    output: str,
    user_prompt: str,
    judge: tuple[Provider, str] | None,
) -> list[tuple[Score, float]]:
    scored = []
    for spec in suite.scorers_for(case):
        if spec.type == "llm_judge":
            provider, model = judge if judge else (None, None)
            score = await llm_judge(
                output,
                case.expected,
                spec.options,
                provider=provider,
                model=model,
                case_input=user_prompt,
            )
        else:
            score = get_scorer(spec.type)(output, case.expected, spec.options)
        scored.append((score, spec.weight))
    return scored


async def _run_one(
    suite: Suite,
    prompt: PromptSpec,
    model: ModelSpec,
    case: Case,
    provider: Provider,
    judge: tuple[Provider, str] | None,
    semaphore: asyncio.Semaphore,
    retry_options: Mapping[str, Any],
    cache: ResponseCache | None = None,
) -> CaseResult:
    system, user = prompt.render(case.vars)
    request = CompletionRequest(
        model=model.model,
        prompt=user,
        system=system,
        max_tokens=model.max_tokens,
        temperature=model.temperature,
        case_id=case.id,
        variables=case.vars,
    )
    key = cache_key(model.provider, model.params, request) if cache is not None else None
    hit = cache.get(key) if cache is not None and key else None
    if hit is not None:
        call = CallResult(hit.completion, hit.latency_ms, attempts=0)
    else:
        async with semaphore:
            call = await call_with_retries(provider, request, **retry_options)
        if cache is not None and key and call.completion is not None:
            cache.put(key, call.completion, call.latency_ms)
    completion = call.completion
    result = CaseResult(
        prompt_id=prompt.id,
        model_id=model.id,
        case_id=case.id,
        output=completion.text if completion else "",
        error=call.error,
        input_tokens=completion.input_tokens if completion else 0,
        output_tokens=completion.output_tokens if completion else 0,
        cost_usd=(
            completion_cost(
                suite.pricing, model.model, completion.input_tokens, completion.output_tokens
            )
            if completion
            else 0.0
        ),
        latency_ms=call.latency_ms,
        attempts=call.attempts,
        rendered_prompt=f"[system]\n{system}\n\n[user]\n{user}" if system else user,
        prompt_hash=prompt.content_hash(),
        tags=list(case.tags),
        cached=hit is not None,
    )
    if completion is None:
        return result
    scored = await _score(suite, case, result.output, user, judge)
    total_weight = sum(w for _, w in scored)
    result.scores = [s for s, _ in scored]
    result.score = sum(s.value * w for s, w in scored) / total_weight
    result.passed = all(s.passed for s in result.scores)
    return result


async def run_suite(
    suite: Suite,
    *,
    providers: Mapping[str, Provider] | None = None,
    judge_provider: Provider | None = None,
    retry_options: Mapping[str, Any] | None = None,
    cache: ResponseCache | None = None,
) -> RunResult:
    """Evaluate the full matrix. ``providers`` overrides backends by model id (for tests).

    With ``cache`` completions are looked up before calling a provider and
    successful new ones are stored; failed calls are never cached.
    """
    providers = dict(providers or {})
    for model in suite.models:
        if model.id not in providers:
            providers[model.id] = get_provider(model)
    judge = None
    if suite.judge is not None:
        judge = (judge_provider or get_provider(suite.judge), suite.judge.model)
    semaphore = asyncio.Semaphore(suite.concurrency)
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    tasks = [
        _run_one(
            suite,
            prompt,
            model,
            case,
            providers[model.id],
            judge,
            semaphore,
            retry_options or {},
            cache,
        )
        for prompt in suite.prompts
        for model in suite.models
        for case in suite.cases
    ]
    return RunResult(
        suite=suite.name, started_at=started_at, results=list(await asyncio.gather(*tasks))
    )
