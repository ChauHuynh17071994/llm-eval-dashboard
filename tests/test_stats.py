import pytest

from llm_eval.stats import mcnemar_exact, wilson_interval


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


def test_mcnemar_matches_scipy_binomtest():
    # scipy.stats.binomtest(1, 10, 0.5).pvalue == 0.021484375
    assert mcnemar_exact(9, 1) == pytest.approx(0.021484375)
    assert mcnemar_exact(1, 9) == pytest.approx(0.021484375)
    # 3 vs 2 flips is noise
    assert mcnemar_exact(3, 2) == 1.0


def test_mcnemar_without_discordant_pairs_is_one():
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_single_regression_is_never_significant():
    assert mcnemar_exact(1, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 0)


def test_paired_bootstrap_delta_brackets_the_observed_delta():
    from llm_eval.stats import paired_bootstrap_delta

    # 20 paired cases: 9 regressed, 1 fixed, 10 unchanged -> observed delta -40 points
    pairs = [(True, False)] * 9 + [(False, True)] + [(True, True)] * 7 + [(False, False)] * 3
    low, high = paired_bootstrap_delta(pairs)
    assert low < -0.40 < high
    assert high < 0  # a clear regression: the whole interval is below zero
    assert paired_bootstrap_delta(pairs) == (low, high)  # seeded, reproducible


def test_paired_bootstrap_delta_edge_cases():
    import pytest

    from llm_eval.stats import paired_bootstrap_delta

    assert paired_bootstrap_delta([]) == (0.0, 0.0)
    assert paired_bootstrap_delta([(True, True)] * 5) == (0.0, 0.0)
    assert paired_bootstrap_delta([(False, True)] * 3) == (1.0, 1.0)
    low, high = paired_bootstrap_delta([(True, False), (False, True)] * 5)
    assert low < 0 < high  # balanced flips: no evidence of change
    with pytest.raises(ValueError):
        paired_bootstrap_delta([(True, False)], confidence=1.5)
