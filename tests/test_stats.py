import pytest

from llm_eval.stats import wilson_interval


def test_wilson_matches_reference_values():
    # 15/20: reference interval from statsmodels proportion_confint(method="wilson")
    low, high = wilson_interval(15, 20)
    assert low == pytest.approx(0.5313, abs=1e-4)
    assert high == pytest.approx(0.8881, abs=1e-4)


def test_wilson_stays_inside_unit_interval_at_extremes():
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and 0.25 < high < 0.35
    low, high = wilson_interval(10, 10)
    assert high == 1.0 and 0.65 < low < 0.75


def test_wilson_narrows_with_more_cases():
    small = wilson_interval(8, 10)
    large = wilson_interval(800, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0]) / 5


def test_wilson_handles_empty_and_rejects_bad_counts():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(5, 3)
