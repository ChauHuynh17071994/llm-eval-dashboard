"""Anthropic Messages API provider. Needs ``ANTHROPIC_API_KEY`` and the ``anthropic`` extra."""

from __future__ import annotations

import os
from typing import Any

from .base import Completion, CompletionRequest, ProviderError


class AnthropicProvider:
    def __init__(self, params: dict[str, Any] | None = None, client: Any = None) -> None:
        if client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise ProviderError("ANTHROPIC_API_KEY is not set; use the mock provider offline")
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise ProviderError(
                    "install the optional dependency: pip install 'llm-eval-dashboard[anthropic]'"
                ) from exc
            client = anthropic.AsyncAnthropic(max_retries=0)
        self.client = client

    async def complete(self, request: CompletionRequest) -> Completion:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system:
            kwargs["system"] = request.system
        try:
            message = await self.client.messages.create(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            retryable = status in (408, 409, 429) or (status is not None and status >= 500)
            raise ProviderError(f"anthropic request failed: {exc}", retryable=retryable) from exc
        text = "".join(
            block.text for block in message.content if getattr(block, "type", "") == "text"
        )
        return Completion(
            text=text,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )
