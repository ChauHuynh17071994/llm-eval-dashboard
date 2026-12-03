"""Provider interface shared by the mock and real backends."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    prompt: str
    system: str | None = None
    max_tokens: int = 512
    temperature: float = 0.0
    case_id: str | None = None
    variables: dict[str, Any] = field(default_factory=dict, compare=False)
    """The case vars, so offline providers can match on them instead of the full prompt."""


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class ProviderError(Exception):
    """Raised by providers. ``retryable`` marks transient failures (rate limits, 5xx)."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class Provider(Protocol):
    async def complete(self, request: CompletionRequest) -> Completion: ...


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for providers without usage data."""
    return max(1, math.ceil(len(text) / 4)) if text else 0
