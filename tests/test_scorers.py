import pytest

from llm_eval.scorers import contains, exact_match, get_scorer, json_fields, json_schema, regex


def test_exact_match_is_case_and_whitespace_insensitive_by_default():
    assert exact_match("  Billing\n", "billing", {}).passed
    assert not exact_match("Billing", "billing", {"case_sensitive": True}).passed


def test_exact_match_accepts_a_list_of_answers():
    score = exact_match("bug", ["bug", "defect"], {})
    assert score.value == 1.0
    assert not exact_match("other", ["bug", "defect"], {}).passed


def test_exact_match_without_expected_is_a_config_error():
    with pytest.raises(ValueError):
        exact_match("x", None, {})


def test_contains_scores_fraction_found():
    score = contains("Refund issued to order 42", ["refund", "order 42", "apology"], {})
    assert score.value == pytest.approx(2 / 3)
    assert not score.passed
    assert "apology" in score.detail


def test_contains_any_mode():
    assert contains("we will refund you", ["refund", "credit"], {"mode": "any"}).passed


def test_regex_search_and_fullmatch():
    assert regex("Invoice INV-2024-001 received", r"INV-\d{4}-\d{3}", {}).passed
    assert not regex("Invoice INV-2024-001", r"INV-\d{4}-\d{3}", {"fullmatch": True}).passed
    assert regex("inv-2024-001", None, {"pattern": r"INV-\d{4}-\d{3}", "fullmatch": True}).passed


SCHEMA = {
    "type": "object",
    "required": ["name", "total"],
    "properties": {"name": {"type": "string"}, "total": {"type": "number"}},
}


def test_json_schema_accepts_fenced_valid_json():
    assert json_schema(
        '```json\n{"name": "Acme", "total": 12.5}\n```', None, {"schema": SCHEMA}
    ).passed


def test_json_schema_reports_validation_error_path():
    score = json_schema('{"name": "Acme", "total": "12"}', None, {"schema": SCHEMA})
    assert not score.passed
    assert score.detail.startswith("total:")


def test_json_schema_rejects_invalid_json():
    score = json_schema("not json", None, {"schema": SCHEMA})
    assert score.value == 0.0 and "invalid JSON" in score.detail


def test_registry_rejects_unknown_scorer():
    assert get_scorer("regex") is regex
    with pytest.raises(ValueError, match="unknown scorer"):
        get_scorer("bleu")


EXPECTED = {"vendor": "Nordic Parts Oy", "total": 1240.5, "currency": "EUR", "paid": False}


def test_json_fields_scores_fraction_of_correct_fields():
    out = '{"vendor": "nordic parts oy", "total": "1240.50", "currency": "USD", "paid": false}'
    score = json_fields(out, EXPECTED, {})
    assert score.value == 0.75
    assert not score.passed
    assert "currency" in score.detail


def test_json_fields_tolerance_and_threshold():
    out = '{"vendor": "Nordic Parts Oy", "total": 1240.0, "currency": "EUR", "paid": false}'
    assert not json_fields(out, EXPECTED, {}).passed
    assert json_fields(out, EXPECTED, {"tolerance": 1}).passed
    assert json_fields(out, EXPECTED, {"pass_threshold": 0.75}).passed


def test_json_fields_rejects_non_objects():
    assert json_fields("[1, 2]", EXPECTED, {}).detail == "output is not a JSON object"
    assert json_fields("nope", EXPECTED, {}).value == 0.0
    with pytest.raises(ValueError):
        json_fields("{}", None, {})


def test_similarity_tolerates_small_wording_differences():
    from llm_eval.scorers import similarity

    s = similarity("Helsinki,  Finland", "helsinki finland", {})
    assert s.passed and s.value > 0.9
    assert similarity("Espoo", "Helsinki", {}).passed is False
    assert "threshold 0.8" in similarity("Espoo", "Helsinki", {}).detail


def test_similarity_uses_the_closest_accepted_answer_and_threshold():
    from llm_eval.scorers import similarity

    s = similarity("colour", ["color", "hue"], {"threshold": 0.9})
    assert s.value == pytest.approx(10 / 11)
    assert s.passed
    assert similarity("colour", ["color"], {"threshold": 0.95}).passed is False
    with pytest.raises(ValueError):
        similarity("x", None, {})
