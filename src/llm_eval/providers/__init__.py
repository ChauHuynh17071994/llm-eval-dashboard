"""Provider registry."""

from __future__ import annotations

from ..config import ModelSpec
from .base import Completion, CompletionRequest, Provider, ProviderError, estimate_tokens
from .mock import MockProvider


def get_provider(spec: ModelSpec) -> Provider:
    if spec.provider == "mock":
        return MockProvider(spec.params)
    if spec.provider == "anthropic":
        from .anthropic import AnthropicProvider

        return AnthropicProvider(spec.params)
    raise ProviderError(f"unknown provider {spec.provider!r} for model {spec.id!r}")


__all__ = [
    "Completion",
    "CompletionRequest",
    "MockProvider",
    "Provider",
    "ProviderError",
    "estimate_tokens",
    "get_provider",
]
