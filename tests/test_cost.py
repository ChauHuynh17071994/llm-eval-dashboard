import pytest

from llm_eval.config import Price
from llm_eval.cost import completion_cost, total_cost

PRICING = {"model-a": Price(input_per_mtok=3.0, output_per_mtok=15.0)}


def test_completion_cost_uses_per_million_prices():
    assert completion_cost(PRICING, "model-a", 1_000, 200) == pytest.approx(0.006)


def test_unpriced_model_is_unknown_not_free():
    assert completion_cost(PRICING, "model-b", 10, 10) is None


def test_negative_tokens_are_rejected():
    with pytest.raises(ValueError):
        completion_cost(PRICING, "model-a", -1, 0)


def test_total_cost_is_unknown_if_any_call_unpriced():
    assert total_cost([0.1, 0.2]) == pytest.approx(0.3)
    assert total_cost([0.1, None]) is None
    assert total_cost([]) == 0
