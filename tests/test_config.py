import pytest
from pydantic import ValidationError

from llm_eval.config import Suite, load_suite

BASE = {
    "name": "demo",
    "prompts": [{"id": "p1", "template": "Classify: {text}"}],
    "models": [{"id": "m1", "provider": "mock", "model": "mock-1"}],
    "cases": [{"id": "c1", "vars": {"text": "hello"}, "expected": "greeting"}],
    "scorers": [{"type": "exact_match"}],
}


def test_load_suite_from_yaml(tmp_path):
    path = tmp_path / "suite.yaml"
    path.write_text(
        """
name: demo
prompts:
  - id: p1
    system: "You label {kind}."
    template: "Classify: {text}"
models:
  - id: m1
    provider: mock
    model: mock-1
cases:
  - id: c1
    vars: {text: hello, kind: tickets}
    expected: greeting
scorers:
  - type: exact_match
pricing:
  mock-1: {input_per_mtok: 1.0, output_per_mtok: 2.0}
"""
    )
    suite = load_suite(path)
    assert suite.name == "demo"
    assert suite.pricing["mock-1"].output_per_mtok == 2.0
    system, user = suite.prompts[0].render(suite.cases[0].vars)
    assert system == "You label tickets."
    assert user == "Classify: hello"


def test_case_scorers_override_suite_defaults():
    data = {**BASE, "cases": [{**BASE["cases"][0], "scorers": [{"type": "contains"}]}]}
    suite = Suite.model_validate(data)
    assert [s.type for s in suite.scorers_for(suite.cases[0])] == ["contains"]


def test_missing_template_var_is_rejected():
    data = {**BASE, "cases": [{"id": "c1", "vars": {}}]}
    with pytest.raises(ValidationError, match="missing vars"):
        Suite.model_validate(data)


def test_duplicate_ids_are_rejected():
    data = {**BASE, "models": BASE["models"] * 2}
    with pytest.raises(ValidationError, match="duplicate ids: m1"):
        Suite.model_validate(data)


def test_case_without_any_scorer_is_rejected():
    data = {**BASE, "scorers": []}
    with pytest.raises(ValidationError, match="no scorers"):
        Suite.model_validate(data)


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        Suite.model_validate({**BASE, "promts": []})


def test_non_mapping_file_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(ValueError, match="mapping"):
        load_suite(path)


def test_prompt_content_hash_is_stable_and_content_based():
    from llm_eval.config import PromptSpec

    a = PromptSpec(id="p1", template="Classify: {text}")
    assert a.content_hash() == PromptSpec(id="renamed", template="Classify: {text}").content_hash()
    assert len(a.content_hash()) == 12
    assert a.content_hash() != PromptSpec(id="p1", template="Label: {text}").content_hash()
    with_system = PromptSpec(id="p1", template="Classify: {text}", system="Be brief.")
    assert with_system.content_hash() != a.content_hash()


def test_subset_by_tag_and_case_id():
    import pytest
    from conftest import make_suite

    cases = [
        {"id": "a", "vars": {"text": "x"}, "expected": "bug", "tags": ["easy"]},
        {"id": "b", "vars": {"text": "y"}, "expected": "bug", "tags": ["hard", "en"]},
        {"id": "c", "vars": {"text": "z"}, "expected": "bug", "tags": ["en"]},
    ]
    suite = make_suite(cases=cases)
    assert [c.id for c in suite.subset(tags=["en"]).cases] == ["b", "c"]
    assert [c.id for c in suite.subset(case_ids=["c", "a"]).cases] == ["a", "c"]
    assert [c.id for c in suite.subset(tags=["en"], case_ids=["a", "b"]).cases] == ["b"]
    assert len(suite.cases) == 3  # the original is untouched
    with pytest.raises(ValueError, match="unknown case ids: nope"):
        suite.subset(case_ids=["nope"])
    with pytest.raises(ValueError, match="no cases match"):
        suite.subset(tags=["missing"])
