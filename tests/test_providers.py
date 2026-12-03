import asyncio
from types import SimpleNamespace

import pytest

from llm_eval.config import ModelSpec
from llm_eval.providers import (
    CompletionRequest,
    MockProvider,
    ProviderError,
    estimate_tokens,
    get_provider,
)
from llm_eval.providers.anthropic import AnthropicProvider


def run(coro):
    return asyncio.run(coro)


def test_mock_resolves_case_response_then_rules_then_default():
    provider = MockProvider(
        {
            "responses": {"c1": "billing"},
            "rules": [
                {"pattern": r"refund", "response": "billing"},
                {"pattern": r"crash", "response": "bug"},
            ],
            "default": "other",
        }
    )
    assert (
        run(provider.complete(CompletionRequest("m", "anything", case_id="c1"))).text == "billing"
    )
    assert run(provider.complete(CompletionRequest("m", "App CRASHES on start"))).text == "bug"
    assert run(provider.complete(CompletionRequest("m", "hello"))).text == "other"


def test_mock_reports_estimated_token_usage():
    completion = run(
        MockProvider({"default": "abcdefgh"}).complete(CompletionRequest("m", "x" * 40))
    )
    assert completion.input_tokens == 10
    assert completion.output_tokens == 2


def test_estimate_tokens_handles_empty_text():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1


def test_registry_builds_mock_and_rejects_unknown():
    assert isinstance(get_provider(ModelSpec(id="a", provider="mock", model="m")), MockProvider)
    with pytest.raises(ProviderError, match="unknown provider"):
        get_provider(ModelSpec(id="a", provider="nope", model="m"))


def test_anthropic_requires_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider()


class FakeMessages:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="bug")],
            usage=SimpleNamespace(input_tokens=12, output_tokens=1),
        )


def test_anthropic_maps_request_and_usage():
    messages = FakeMessages()
    provider = AnthropicProvider(client=SimpleNamespace(messages=messages))
    completion = run(provider.complete(CompletionRequest("claude-x", "hi", system="sys")))
    assert completion.text == "bug"
    assert (completion.input_tokens, completion.output_tokens) == (12, 1)
    assert messages.calls[0]["system"] == "sys"
    assert messages.calls[0]["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(("status", "retryable"), [(429, True), (529, True), (400, False)])
def test_anthropic_marks_transient_errors_retryable(status, retryable):
    error = RuntimeError("boom")
    error.status_code = status
    provider = AnthropicProvider(client=SimpleNamespace(messages=FakeMessages(error)))
    with pytest.raises(ProviderError) as info:
        run(provider.complete(CompletionRequest("claude-x", "hi")))
    assert info.value.retryable is retryable


def test_mock_match_var_ignores_template_text():
    provider = MockProvider(
        {
            "match_var": "ticket",
            "rules": [{"pattern": "billing", "response": "billing"}],
            "default": "bug",
        }
    )
    request = CompletionRequest(
        "m", "Labels: billing, bug. Ticket: it broke", variables={"ticket": "it broke"}
    )
    assert run(provider.complete(request)).text == "bug"


def test_mock_extract_builds_json_from_regex_captures():
    import json

    provider = MockProvider(
        {
            "match_var": "email",
            "extract": {
                "order_id": r"order\s+#?(\d+)",
                "amount": {"pattern": r"(\d+[.,]\d{2})\s*EUR", "type": "float"},
                "count": {"pattern": r"(\d+) items", "type": "int"},
            },
        }
    )
    request = CompletionRequest("m", "prompt", variables={"email": "Order #881 was 12,50 EUR"})
    assert json.loads(run(provider.complete(request)).text) == {
        "order_id": "881",
        "amount": 12.5,
        "count": None,
    }


def test_mock_extract_rejects_unknown_type():
    with pytest.raises(ValueError, match="extract type"):
        MockProvider({"extract": {"x": {"pattern": "a", "type": "date"}}})
