from test_cli import SUITE

from llm_eval.cli import main


def make_baseline(tmp_path, capsys):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db = str(tmp_path / "e.db")
    assert main(["run", str(suite), "--db", db]) == 0
    baseline = tmp_path / "baseline.json"
    assert main(["report", "--db", db, "--format", "json", "--out", str(baseline)]) == 0
    capsys.readouterr()
    return suite, db, baseline


def test_gate_passes_when_accuracy_holds(tmp_path, capsys):
    suite, db, baseline = make_baseline(tmp_path, capsys)
    assert main(["run", str(suite), "--db", db]) == 0
    assert main(["gate", str(baseline), "--db", db]) == 0
    assert "PASS" in capsys.readouterr().out


def test_gate_fails_on_regression_beyond_allowed_drop(tmp_path, capsys):
    suite, db, baseline = make_baseline(tmp_path, capsys)
    suite.write_text(SUITE.replace("response: billing", "response: refunds"))
    assert main(["run", str(suite), "--db", db]) == 0
    capsys.readouterr()
    assert main(["gate", str(baseline), "--db", db]) == 1
    out = capsys.readouterr().out
    assert out.startswith("## Eval gate: cli-demo\n\nFAIL")
    assert "regressed: p1 / rules / c1" in out
    assert main(["gate", str(baseline), "--db", db, "--max-drop", "0.5"]) == 0


def test_gate_without_matching_run_is_an_error(tmp_path, capsys):
    _, _, baseline = make_baseline(tmp_path, capsys)
    assert main(["gate", str(baseline), "--db", str(tmp_path / "other.db")]) == 2


def test_gate_alpha_ignores_drops_that_are_not_significant(tmp_path, capsys):
    suite, db, baseline = make_baseline(tmp_path, capsys)
    suite.write_text(SUITE.replace("response: billing", "response: refunds"))
    assert main(["run", str(suite), "--db", db]) == 0
    capsys.readouterr()
    # one regressed case out of two: a real drop, but p = 1.0
    assert main(["gate", str(baseline), "--db", db, "--alpha", "0.05"]) == 0
    out = capsys.readouterr().out
    assert "PASS: no group dropped more than 0% accuracy (McNemar p < 0.05)" in out


def test_gate_failures_with_alpha_keeps_significant_drops():
    from llm_eval.report import Comparison, GroupDelta, gate_failures

    noisy = GroupDelta("p", "noisy", 1.0, 0.8, regressed=2, fixed=0, p_value=0.5)
    real = GroupDelta("p", "real", 1.0, 0.5, regressed=10, fixed=0, p_value=0.002)
    cmp = Comparison([noisy, real], [], [])
    assert gate_failures(cmp, 0.0) == [noisy, real]
    assert gate_failures(cmp, 0.0, alpha=0.05) == [real]


def test_budget_failures_on_cost_and_latency():
    from llm_eval.report import Comparison, GroupDelta, budget_failures

    pricier = GroupDelta("p", "m1", 1.0, 1.0, base_cost_usd=0.10, head_cost_usd=0.13)
    unknown = GroupDelta("p", "m2", 1.0, 1.0, base_cost_usd=None, head_cost_usd=0.5)
    slow = GroupDelta(
        "p", "m3", 1.0, 1.0, base_cost_usd=0.1, head_cost_usd=0.1, head_p95_latency_ms=2500
    )
    cmp = Comparison([pricier, unknown, slow], [], [])
    assert budget_failures(cmp) == []
    problems = budget_failures(cmp, max_cost_increase=0.2, max_p95_ms=2000)
    assert problems == [
        "p / m1: cost $0.1000 -> $0.1300 (+30%, allowed +20%)",
        "p / m3: p95 latency 2500 ms > 2000 ms",
    ]
    assert budget_failures(cmp, max_cost_increase=0.3) == []
    free = GroupDelta("p", "m4", 1.0, 1.0, base_cost_usd=0.0, head_cost_usd=0.01)
    assert free.cost_increase == float("inf")


def test_gate_cli_fails_on_cost_budget(tmp_path, capsys):
    suite, db, baseline = make_baseline(tmp_path, capsys)
    # same answers, 10x the price per token
    suite.write_text(
        SUITE.replace(
            "input_per_mtok: 1.0, output_per_mtok: 5.0",
            "input_per_mtok: 10.0, output_per_mtok: 50.0",
        )
    )
    assert main(["run", str(suite), "--db", db]) == 0
    capsys.readouterr()
    assert main(["gate", str(baseline), "--db", db]) == 0
    capsys.readouterr()
    assert main(["gate", str(baseline), "--db", db, "--max-cost-increase", "0.5"]) == 1
    out = capsys.readouterr().out
    assert "PASS: no group dropped" in out and "FAIL: 1 budget check(s)" in out
    assert "(+900%, allowed +50%)" in out
