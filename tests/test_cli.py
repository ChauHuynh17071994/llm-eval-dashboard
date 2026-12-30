import json

from llm_eval.cli import main

SUITE = """
name: cli-demo
prompts:
  - id: p1
    template: "Label: {text}"
models:
  - id: rules
    provider: mock
    model: mock-rules
    params:
      rules: [{pattern: refund, response: billing}]
      default: bug
cases:
  - {id: c1, vars: {text: refund please}, expected: billing}
  - {id: c2, vars: {text: it crashed}, expected: bug}
scorers:
  - type: exact_match
pricing:
  mock-rules: {input_per_mtok: 1.0, output_per_mtok: 5.0}
"""


def test_run_report_and_compare(tmp_path, capsys):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db = str(tmp_path / "evals.db")

    assert main(["run", str(suite), "--db", db, "--label", "base"]) == 0
    out = capsys.readouterr().out
    assert "| p1 | rules | 100% (2/2)" in out

    suite.write_text(SUITE.replace("response: billing", "response: refunds"))
    assert main(["run", str(suite), "--db", db]) == 0
    capsys.readouterr()

    assert main(["report", "--db", db, "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"][0]["accuracy"] == 0.5

    assert main(["compare", "1", "2", "--db", db]) == 0
    out = capsys.readouterr().out
    assert "| p1 | rules | 100% | 50% | -50% |" in out
    assert "regressed: p1 / rules / c1" in out


def test_report_without_runs_fails(tmp_path, capsys):
    assert main(["report", "--db", str(tmp_path / "empty.db")]) == 1
    assert "no runs" in capsys.readouterr().err


def test_out_writes_file(tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    out = tmp_path / "reports" / "run.md"
    assert main(["run", str(suite), "--db", str(tmp_path / "e.db"), "--out", str(out)]) == 0
    assert out.read_text().startswith("## cli-demo (run 1)")


def test_export_csv_and_json(tmp_path, capsys):
    import csv

    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db = str(tmp_path / "evals.db")
    assert main(["run", str(suite), "--db", db, "--label", "nightly"]) == 0
    capsys.readouterr()

    out_csv = tmp_path / "out" / "results.csv"
    assert main(["export", "--db", db, "--out", str(out_csv)]) == 0
    rows = list(csv.DictReader(out_csv.open()))
    assert [r["case_id"] for r in rows] == ["c1", "c2"]
    assert all(r["passed"] == "1" for r in rows)

    assert main(["export", "--db", db, "--format", "json", "--run", "1"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["run_id"] == 1 and data["label"] == "nightly"
    assert len(data["results"]) == 2


def test_export_without_runs_is_an_error(tmp_path, capsys):
    assert main(["export", "--db", str(tmp_path / "empty.db")]) == 1
    assert "no runs" in capsys.readouterr().err


def test_report_by_tag_in_markdown_and_json(tmp_path, capsys):
    import json

    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db = str(tmp_path / "e.db")
    assert main(["run", str(suite), "--db", db]) == 0
    capsys.readouterr()
    assert main(["report", "--db", db, "--by-tag"]) == 0
    assert "accuracy by tag" in capsys.readouterr().out
    assert main(["report", "--db", db, "--by-tag", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows and {"prompt_id", "model_id", "tag", "accuracy", "ci_low"} <= rows[0].keys()


def test_run_with_cache_reports_hits_and_persists_the_flag(tmp_path, capsys):
    from llm_eval.store import load_run

    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db, cache = str(tmp_path / "e.db"), str(tmp_path / "cache.db")
    assert main(["run", str(suite), "--db", db, "--cache", cache]) == 0
    assert "cache: 0/2 hits, saved $0.000000" in capsys.readouterr().err
    assert main(["run", str(suite), "--db", db, "--cache", cache]) == 0
    err = capsys.readouterr().err
    assert "cache: 2/2 hits" in err and "saved $0.000000" not in err
    assert [r.cached for r in load_run(db, 1).results] == [False, False]
    assert [r.cached for r in load_run(db, 2).results] == [True, True]


def test_run_subset_by_case_and_bad_filter(tmp_path, capsys):
    from llm_eval.store import load_run

    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db = str(tmp_path / "e.db")
    assert main(["run", str(suite), "--db", db, "--case", "c2"]) == 0
    assert [r.case_id for r in load_run(db, 1).results] == ["c2"]
    assert main(["run", str(suite), "--db", db, "--tag", "missing"]) == 2
    assert "no cases match" in capsys.readouterr().err


def test_runs_lists_stored_runs_in_markdown_and_json(tmp_path, capsys):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db = str(tmp_path / "e.db")
    assert main(["run", str(suite), "--db", db, "--label", "base"]) == 0
    assert main(["run", str(suite), "--db", db, "--case", "c1"]) == 0
    capsys.readouterr()
    assert main(["runs", "--db", db]) == 0
    out = capsys.readouterr().out
    assert "| 1 | cli-demo | base |" in out and "| 2 | 100% | 0 |" in out
    assert main(["runs", "--db", db, "--last", "1", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["id"], r["results"], r["accuracy"]) for r in rows] == [(2, 1, 1.0)]
    assert rows[0]["cost_usd"] > 0


def test_validate_reports_matrix_size_and_problems(tmp_path, capsys):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    assert main(["validate", str(suite)]) == 0
    out = capsys.readouterr().out
    assert "1 prompts x 1 models x 2 cases = 2 calls" in out
    assert "models needing an API key: none" in out and out.endswith("OK\n")

    suite.write_text(SUITE.replace("type: exact_match", "type: exakt"))
    assert main(["validate", str(suite)]) == 2
    assert "unknown scorer 'exakt'" in capsys.readouterr().out

    suite.write_text(SUITE.replace("name: cli-demo", "nme: cli-demo"))
    assert main(["validate", str(suite)]) == 2
    assert "invalid suite" in capsys.readouterr().err


def test_validate_example_suites():
    for path in ("examples/support_tickets.yaml", "examples/extraction.yaml"):
        assert main(["validate", path]) == 0


def test_report_html_writes_a_page(tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db, out = str(tmp_path / "e.db"), tmp_path / "report.html"
    assert main(["run", str(suite), "--db", db]) == 0
    assert main(["report", "--db", db, "--format", "html", "--out", str(out)]) == 0
    page = out.read_text()
    assert "<title>cli-demo (run 1)</title>" in page and "Every case passed." in page
