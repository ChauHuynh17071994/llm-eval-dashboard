"""LLM-as-judge scorer: a judge model grades an output against a rubric on a 1-5 scale.

The judge needs a real model (configured as ``judge:`` in the suite). Its score
is normalised to [0, 1] as (score - 1) / 4 and passes at ``pass_threshold``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .providers import CompletionRequest, Provider, ProviderError
from .scorers import Score

JUDGE_SYSTEM = (
    "You are a strict evaluator. Grade the RESPONSE against the RUBRIC. "
    'Reply with JSON only: {"score": <integer 1-5>, "reason": "<one sentence>"}.'
)

JUDGE_TEMPLATE = """RUBRIC:
{rubric}

INPUT:
{input}

REFERENCE (may be empty):
{reference}

RESPONSE:
{output}"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def build_judge_prompt(rubric: str, case_input: str, output: str, reference: Any) -> str:
    return JUDGE_TEMPLATE.format(
        rubric=rubric.strip(),
        input=case_input,
        reference="" if reference is None else reference,
        output=output,
    )


def parse_verdict(text: str) -> tuple[int, str]:
    match = _JSON_OBJECT.search(text)
    if not match:
        raise ValueError(f"judge did not return JSON: {text[:80]!r}")
    data = json.loads(match.group(0))
    score = int(data["score"])
    if not 1 <= score <= 5:
        raise ValueError(f"judge score out of range: {score}")
    return score, str(data.get("reason", ""))


async def llm_judge(
    output: str,
    expected: Any,
    options: dict[str, Any],
    *,
    provider: Provider | None,
    model: str | None,
    case_input: str = "",
) -> Score:
    rubric = options.get("rubric")
    if not rubric:
        raise ValueError("llm_judge needs a 'rubric' option")
    if provider is None or model is None:
        return Score("llm_judge", 0.0, False, "skipped: no judge model configured")
    threshold = float(options.get("pass_threshold", 0.75))
    request = CompletionRequest(
        model=model,
        system=JUDGE_SYSTEM,
        prompt=build_judge_prompt(rubric, case_input, output, expected),
        max_tokens=200,
        temperature=0.0,
    )
    try:
        completion = await provider.complete(request)
        raw, reason = parse_verdict(completion.text)
    except (ProviderError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return Score("llm_judge", 0.0, False, f"judge error: {exc}")
    value = (raw - 1) / 4
    return Score("llm_judge", value, value >= threshold, f"{raw}/5 {reason}".strip())
