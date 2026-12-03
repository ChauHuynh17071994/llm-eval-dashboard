"""Deterministic offline provider so suites, tests and CI run without API keys.

Answers are resolved in order: an explicit per-case response, then the first
regex rule matching the rendered prompt, then ``default``.
"""

from __future__ import annotations

import re
from typing import Any

from .base import Completion, CompletionRequest, estimate_tokens


class MockProvider:
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        params = params or {}
        self.responses: dict[str, str] = dict(params.get("responses", {}))
        self.rules = [
            (re.compile(rule["pattern"], re.IGNORECASE), str(rule["response"]))
            for rule in params.get("rules", [])
        ]
        self.default: str = str(params.get("default", ""))

    def answer(self, request: CompletionRequest) -> str:
        if request.case_id is not None and request.case_id in self.responses:
            return self.responses[request.case_id]
        for pattern, response in self.rules:
            if pattern.search(request.prompt):
                return response
        return self.default

    async def complete(self, request: CompletionRequest) -> Completion:
        text = self.answer(request)
        prompt_text = (request.system or "") + request.prompt
        return Completion(
            text=text,
            input_tokens=estimate_tokens(prompt_text),
            output_tokens=estimate_tokens(text),
        )
