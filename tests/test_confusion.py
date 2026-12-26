import asyncio

import pytest
from conftest import make_suite

from llm_eval.cli import main
from llm_eval.confusion import OTHER, confusion_matrices, label_map, markdown_confusion
from llm_eval.runner import run_suite


def matrices(suite):
    return {
        (m.prompt_id, m.model_id): m
        for m in confusion_matrices(asyncio.run(run_suite(suite)), suite)
    }


def test_counts_hits_confusions_and_unknown_outputs():
    suite = make_suite()
    got = matrices(suite)
    good = got[("short", "good")]
    assert good.labels == ["billing", "bug"]
    assert good.count("billing", "billing") == 1 and good.count("bug", "bug") == 1
    assert good.macro_f1() == 1.0
    lazy = got[("short", "lazy")]  # always answers "other", which is not a label
    assert lazy.count("billing", OTHER) == 1 and lazy.count("bug", OTHER) == 1
    assert all(s.precision is None and s.recall == 0.0 for s in lazy.label_stats())
    assert lazy.macro_f1() == 0.0


def test_precision_recall_f1_for_a_confused_label():
    cases = [
        {"id": "c1", "vars": {"text": "refund"}, "expected": "billing"},
        {"id": "c2", "vars": {"text": "crash"}, "expected": "bug"},
        {"id": "c3", "vars": {"text": "slow"}, "expected": "billing"},
    ]
    good = matrices(make_suite(cases=cases))[("short", "good")]  # c3 -> default "bug"
    stats = {s.label: s for s in good.label_stats()}
    assert stats["billing"].precision == 1.0 and stats["billing"].recall == 0.5
    assert stats["bug"].precision == 0.5 and stats["bug"].recall == 1.0
    assert stats["bug"].f1 == pytest.approx(2 / 3)
    table = markdown_confusion(good)
    assert "| billing | 1 | 1 |" in table
    assert OTHER not in table  # no unknown outputs, no extra column


def test_non_label_suite_is_rejected():
    suite = make_suite(cases=[{"id": "c1", "vars": {"text": "x"}, "expected": {"a": 1}}])
    with pytest.raises(ValueError, match="single string label"):
        label_map(suite)


def test_confusion_cli_markdown_and_json(tmp_path, capsys):
    import json

    from test_cli import SUITE

    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    db = str(tmp_path / "e.db")
    assert main(["run", str(suite), "--db", db]) == 0
    capsys.readouterr()
    assert main(["confusion", str(suite), "--db", db]) == 0
    assert "expected \\ predicted" in capsys.readouterr().out
    assert main(["confusion", str(suite), "--db", db, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload and "macro_f1" in payload[0]
    assert main(["confusion", str(suite), "--db", str(tmp_path / "none.db")]) == 1
