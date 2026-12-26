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
