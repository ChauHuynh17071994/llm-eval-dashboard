"""Deterministic offline provider so suites, tests and CI run without API keys.

Answers are resolved in order: an explicit per-case response, then the first
regex rule matching the rendered prompt, then ``default``.

Rules search the rendered prompt, or only the case variable named by
``match_var`` so template text (e.g. a list of labels) cannot trigger them.

``extract`` turns the mock into a rule-based extractor: a mapping of field
name to a regex (first capture group wins) or to ``{pattern, type}`` with type
``str``/``float``/``int``. The answer is the JSON object of matched fields,
with ``null`` for fields that did not match.

Optional knobs for exercising the runner: ``latency_ms`` sleeps before
answering, and ``fail_times`` raises that many retryable errors per case
before succeeding.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from typing import Any

from .base import Completion, CompletionRequest, ProviderError, estimate_tokens


class MockProvider:
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        params = params or {}
        self.responses: dict[str, str] = dict(params.get("responses", {}))
        self.rules = [
            (re.compile(rule["pattern"], re.IGNORECASE), str(rule["response"]))
            for rule in params.get("rules", [])
        ]
        self.default: str = str(params.get("default", ""))
        self.extract = {
            name: _compile_field(spec) for name, spec in params.get("extract", {}).items()
        }
        self.match_var: str | None = params.get("match_var")
        self.latency_ms = float(params.get("latency_ms", 0))
        self.fail_times = int(params.get("fail_times", 0))
        self._failures: Counter[str | None] = Counter()

    def answer(self, request: CompletionRequest) -> str:
        if request.case_id is not None and request.case_id in self.responses:
            return self.responses[request.case_id]
        text = str(request.variables.get(self.match_var, "")) if self.match_var else request.prompt
        if self.extract:
            return json.dumps({name: _extract(text, *spec) for name, spec in self.extract.items()})
        for pattern, response in self.rules:
            if pattern.search(text):
                return response
        return self.default

    async def complete(self, request: CompletionRequest) -> Completion:
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        if self._failures[request.case_id] < self.fail_times:
            self._failures[request.case_id] += 1
            raise ProviderError("mock transient failure", retryable=True)
        text = self.answer(request)
        prompt_text = (request.system or "") + request.prompt
        return Completion(
            text=text,
            input_tokens=estimate_tokens(prompt_text),
            output_tokens=estimate_tokens(text),
        )


_CASTS = {"str": str, "float": float, "int": int}


def _compile_field(spec: str | dict[str, Any]) -> tuple[re.Pattern[str], str]:
    if isinstance(spec, str):
        spec = {"pattern": spec}
    kind = spec.get("type", "str")
    if kind not in _CASTS:
        raise ValueError(f"unknown extract type {kind!r}")
    return re.compile(spec["pattern"], re.IGNORECASE | re.MULTILINE), kind


def _extract(text: str, pattern: re.Pattern[str], kind: str) -> Any:
    match = pattern.search(text)
    if not match:
        return None
    value = (match.group(1) if match.groups() else match.group(0)).strip()
    if kind in ("float", "int"):
        value = value.replace(" ", "").replace(",", ".")
    try:
        return _CASTS[kind](value)
    except ValueError:
        return None
