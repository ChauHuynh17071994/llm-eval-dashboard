import asyncio
import csv
import io
import json

from conftest import make_suite

from llm_eval.export import CSV_COLUMNS, to_csv, to_json
from llm_eval.runner import run_suite


def _run():
    return asyncio.run(run_suite(make_suite()))


def test_csv_has_one_row_per_result_and_flattened_scores():
    run = _run()
    rows = list(csv.DictReader(io.StringIO(to_csv(run))))
    assert len(rows) == len(run.results) == 8
    assert list(rows[0])[: len(CSV_COLUMNS)] == CSV_COLUMNS
    assert "score.exact_match" in rows[0]
    first = run.results[0]
    assert rows[0]["case_id"] == first.case_id
    assert rows[0]["prompt_hash"] == first.prompt_hash
    assert rows[0]["passed"] == str(int(first.passed))
    assert float(rows[0]["score.exact_match"]) == first.scores[0].value


def test_csv_leaves_unknown_cost_empty_and_quotes_commas():
    run = _run()
    lazy = next(r for r in run.results if r.model_id == "lazy")
    lazy.output = 'other, "maybe"'
    rows = list(csv.DictReader(io.StringIO(to_csv(run))))
    row = next(r for r in rows if r["model_id"] == "lazy" and r["case_id"] == lazy.case_id)
    assert row["cost_usd"] == ""  # mock-lazy has no price
    assert row["output"] == 'other, "maybe"'


def test_json_export_keeps_scorer_details_and_metadata():
    run = _run()
    data = json.loads(to_json(run, run_id=3, label="v1"))
    assert data["run_id"] == 3 and data["label"] == "v1"
    assert data["suite"] == "tickets"
    assert len(data["results"]) == 8
    details = [r["scores"][0]["detail"] for r in data["results"]]
    assert any(d.startswith("expected one of") for d in details)
