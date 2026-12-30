import asyncio
from pathlib import Path

import pytest
from conftest import make_suite

from llm_eval.dashboard.data import case_rows, diff_rows, leaderboard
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


def lazy_everywhere():
    return make_suite(
        models=[
            {"id": "good", "provider": "mock", "model": "mock-good", "params": {"default": "bug"}},
            {"id": "lazy", "provider": "mock", "model": "mock-lazy", "params": {"default": "bug"}},
        ]
    )


def test_diff_rows_list_flipped_cases_with_outputs():
    base = asyncio.run(run_suite(make_suite()))
    head = asyncio.run(run_suite(lazy_everywhere()))
    groups, cases = diff_rows(base, head)
    assert groups[0]["delta"] == -0.5
    regressed = [c for c in cases if c["status"] == "regressed"]
    assert {(c["prompt"], c["model"], c["case"]) for c in regressed} == {
        ("short", "good", "c1"),
        ("long", "good", "c1"),
    }
    assert regressed[0]["base_output"] == "billing" and regressed[0]["head_output"] == "bug"
    assert "expected one of" in regressed[0]["head_detail"]
    assert cases[-1]["status"] == "fixed"


def test_app_compare_tab_shows_regressions(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    db = tmp_path / "evals.db"
    save_run(db, asyncio.run(run_suite(make_suite())))
    save_run(db, asyncio.run(run_suite(lazy_everywhere())))
    monkeypatch.setenv("LLM_EVAL_DB", str(db))
    at = testing.AppTest.from_file(str(APP)).run(timeout=30)
    assert not at.exception
    assert "Run #1 → #2" in [s.value for s in at.subheader]
    regressed = next(m for m in at.metric if m.label == "Regressed cases")
    assert regressed.value == "2"


def test_case_rows_filters():
    run = asyncio.run(run_suite(make_suite()))
    assert len(case_rows(run)) == 8
    lazy_failed = case_rows(run, model="lazy", failed_only=True)
    assert len(lazy_failed) == 4 and not any(r["passed"] for r in lazy_failed)
    assert {r["prompt"] for r in case_rows(run, prompt="long")} == {"long"}


def test_app_cases_tab_shows_prompt_and_output(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    db = tmp_path / "evals.db"
    save_run(db, asyncio.run(run_suite(make_suite())))
    monkeypatch.setenv("LLM_EVAL_DB", str(db))
    at = testing.AppTest.from_file(str(APP)).run(timeout=30)
    at.toggle[0].set_value(True).run(timeout=30)
    assert not at.exception
    assert "4 result(s)" in [c.value for c in at.caption]
    code = [c.value for c in at.code]
    assert any(v.startswith("Label:") or "Label:" in v for v in code)
    assert "other" in code


def tagged_suite():
    return make_suite(
        cases=[
            {"id": "c1", "vars": {"text": "I want a refund"}, "expected": "billing", "tags": ["a"]},
            {"id": "c2", "vars": {"text": "App crashes"}, "expected": "bug", "tags": ["b"]},
        ]
    )


def test_filter_by_tag_and_run_tags():
    from llm_eval.dashboard.data import filter_by_tag, run_tags

    run = asyncio.run(run_suite(tagged_suite()))
    assert run_tags(run) == ["a", "b"]
    only_a = filter_by_tag(run, "a")
    assert {r.case_id for r in only_a.results} == {"c1"}
    assert filter_by_tag(run, None) is run
    assert case_rows(only_a)[0]["tags"] == "a"


def test_app_tag_filter_scopes_the_leaderboard(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    db = tmp_path / "evals.db"
    save_run(db, asyncio.run(run_suite(tagged_suite())))
    monkeypatch.setenv("LLM_EVAL_DB", str(db))
    at = testing.AppTest.from_file(str(APP)).run(timeout=30)
    tag_box = next(s for s in at.sidebar.selectbox if s.label == "Tag")
    tag_box.set_value("b").run(timeout=30)
    assert not at.exception
    assert any("tag b" in h.value for h in at.subheader)
    assert "4 result(s)" in [c.value for c in at.caption]  # 2 prompts x 2 models x 1 case
