import asyncio
from pathlib import Path

import pytest
from conftest import make_suite

from llm_eval.dashboard.data import leaderboard
from llm_eval.runner import run_suite
from llm_eval.store import save_run

APP = Path(__file__).parents[1] / "src" / "llm_eval" / "dashboard" / "app.py"


def priced_suite():
    return make_suite(
        pricing={
            "mock-good": {"input_per_mtok": 10.0, "output_per_mtok": 10.0},
            "mock-lazy": {"input_per_mtok": 1.0, "output_per_mtok": 1.0},
        }
    )


def test_leaderboard_ranks_by_accuracy_and_marks_pareto_front():
    rows = leaderboard(asyncio.run(run_suite(priced_suite())))
    assert [r["rank"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["model"] == "good" and rows[0]["accuracy"] == 1.0
    # lazy is cheaper but less accurate: both models sit on the front
    assert {r["model"] for r in rows if r["pareto"]} == {"good", "lazy"}
    assert rows[0]["cost_per_1k_cases"] == pytest.approx(rows[0]["cost_usd"] / 2 * 1000)


def test_unpriced_groups_are_never_dominated():
    rows = leaderboard(asyncio.run(run_suite(make_suite())))
    lazy = next(r for r in rows if r["model"] == "lazy")
    assert lazy["cost_usd"] is None and lazy["pareto"]


def test_app_renders_leaderboard_from_store(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    db = tmp_path / "evals.db"
    save_run(db, asyncio.run(run_suite(priced_suite())), label="ci")
    monkeypatch.setenv("LLM_EVAL_DB", str(db))
    at = testing.AppTest.from_file(str(APP)).run(timeout=30)
    assert not at.exception
    assert at.metric[0].value == "100%"
    assert "Leaderboard · tickets · run #1" in at.subheader[0].value


def test_app_shows_hint_on_empty_db(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("LLM_EVAL_DB", str(tmp_path / "empty.db"))
    at = testing.AppTest.from_file(str(APP)).run(timeout=30)
    assert "No runs" in at.info[0].value
