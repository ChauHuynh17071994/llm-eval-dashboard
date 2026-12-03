import asyncio

import pytest

from llm_eval.judge import build_judge_prompt, llm_judge, parse_verdict
from llm_eval.providers import MockProvider


def judge(output, provider, model="judge-1", **options):
    options.setdefault("rubric", "Is the reply polite and does it offer a refund?")
    return asyncio.run(
        llm_judge(output, None, options, provider=provider, model=model, case_input="ticket")
    )


def test_parse_verdict_extracts_json_from_chatter():
    assert parse_verdict('Sure! {"score": 4, "reason": "polite"} done') == (4, "polite")


@pytest.mark.parametrize("text", ["no json here", '{"score": 9}'])
def test_parse_verdict_rejects_bad_output(text):
    with pytest.raises(ValueError):
        parse_verdict(text)


def test_prompt_contains_rubric_input_and_response():
    prompt = build_judge_prompt("Be kind", "the ticket", "the reply", "ref")
    assert "Be kind" in prompt and "the ticket" in prompt and "the reply" in prompt


def test_score_is_normalised_and_thresholded():
    provider = MockProvider({"default": '{"score": 4, "reason": "offers refund"}'})
    score = judge("Sorry, refund issued.", provider)
    assert score.value == 0.75 and score.passed
    assert score.detail.startswith("4/5")
    assert not judge("x", provider, pass_threshold=0.9).passed


def test_missing_judge_model_is_skipped_not_crashed():
    score = judge("x", None, model=None)
    assert not score.passed and score.detail.startswith("skipped")


def test_unparseable_verdict_is_a_failed_score():
    score = judge("x", MockProvider({"default": "I think it's fine"}))
    assert score.value == 0.0 and "judge error" in score.detail


def test_rubric_is_required():
    with pytest.raises(ValueError, match="rubric"):
        judge("x", MockProvider(), rubric="")
