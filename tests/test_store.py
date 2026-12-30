import asyncio

import pytest
from conftest import make_suite

from llm_eval.runner import run_suite
from llm_eval.store import latest_run_id, list_runs, load_run, save_run


@pytest.fixture
def run():
    return asyncio.run(run_suite(make_suite()))


def test_round_trip_preserves_results_and_scores(tmp_path, run):
    db = tmp_path / "evals.db"
    run_id = save_run(db, run, label="baseline")
    loaded = load_run(db, run_id)
    assert loaded.suite == run.suite
    assert loaded.started_at == run.started_at
    assert [(r.prompt_id, r.model_id, r.case_id, r.passed) for r in loaded.results] == [
        (r.prompt_id, r.model_id, r.case_id, r.passed) for r in run.results
    ]
    assert loaded.results[0].scores == run.results[0].scores
    assert loaded.summary() == run.summary()
    assert loaded.results[0].rendered_prompt == "Label: I want a refund"


def test_list_and_latest_runs_filter_by_suite(tmp_path, run):
    db = tmp_path / "evals.db"
    first = save_run(db, run)
    second = save_run(db, run, label="v2")
    assert [r.id for r in list_runs(db)] == [first, second]
    assert list_runs(db)[1].label == "v2"
    assert latest_run_id(db, "tickets") == second
    assert latest_run_id(db, "other-suite") is None


def test_missing_run_raises(tmp_path):
    with pytest.raises(KeyError):
        load_run(tmp_path / "evals.db", 99)


def test_old_database_without_rendered_prompt_is_migrated(tmp_path, run):
    import sqlite3

    from llm_eval.store import SCHEMA

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA.replace("    rendered_prompt TEXT NOT NULL DEFAULT '',\n", ""))
    conn.close()
    run_id = save_run(db, run)
    assert load_run(db, run_id).results[1].rendered_prompt.startswith("Label:")


def test_prompt_hash_is_stored_per_result(tmp_path, run):
    suite = make_suite()
    expected = {p.id: p.content_hash() for p in suite.prompts}
    assert {r.prompt_id: r.prompt_hash for r in run.results} == expected
    loaded = load_run(tmp_path / "evals.db", save_run(tmp_path / "evals.db", run))
    assert [r.prompt_hash for r in loaded.results] == [r.prompt_hash for r in run.results]


def test_old_database_without_prompt_hash_is_migrated(tmp_path, run):
    import sqlite3

    from llm_eval.store import SCHEMA

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA.replace("    prompt_hash   TEXT NOT NULL DEFAULT '',\n", ""))
    conn.execute("INSERT INTO runs (suite, started_at) VALUES ('tickets', '2026-01-01')")
    conn.commit()
    conn.close()
    run_id = save_run(db, run)
    assert load_run(db, run_id).results[0].prompt_hash == run.results[0].prompt_hash


def test_case_tags_are_stored_and_migrated(tmp_path):
    import sqlite3

    from llm_eval.store import SCHEMA

    cases = [
        {"id": "c1", "vars": {"text": "refund"}, "expected": "billing", "tags": ["easy", "en"]},
        {"id": "c2", "vars": {"text": "crash"}, "expected": "bug"},
    ]
    run = asyncio.run(run_suite(make_suite(cases=cases)))
    assert {r.case_id: r.tags for r in run.results} == {"c1": ["easy", "en"], "c2": []}

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA.replace("    tags          TEXT NOT NULL DEFAULT '[]',\n", ""))
    conn.close()
    loaded = load_run(db, save_run(db, run))
    assert {r.case_id: r.tags for r in loaded.results} == {"c1": ["easy", "en"], "c2": []}


def test_old_database_without_cached_column_is_migrated(tmp_path, run):
    import sqlite3

    from llm_eval.store import SCHEMA

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA.replace("    cached        INTEGER NOT NULL DEFAULT 0,\n", ""))
    conn.close()
    loaded = load_run(db, save_run(db, run))
    assert not any(r.cached for r in loaded.results)


def test_run_stats_counts_results_per_run(tmp_path, run):
    from llm_eval.store import run_stats

    db = tmp_path / "e.db"
    save_run(db, run, label="a")
    save_run(db, run)
    stats = run_stats(db)
    assert [s.info.id for s in stats] == [1, 2]
    assert stats[0].results == len(run.results)
    assert stats[0].passed == sum(r.passed for r in run.results)
    assert stats[0].info.label == "a" and stats[0].cached == 0
    assert run_stats(db, suite="other") == []
