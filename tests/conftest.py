"""Shared test helpers: a small two-prompt, two-model mock suite."""

from llm_eval.config import Suite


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
