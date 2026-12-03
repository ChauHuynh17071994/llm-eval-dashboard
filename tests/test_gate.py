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
