"""SQLite results store: runs, per-case results and per-scorer scores."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .runner import CaseResult, RunResult
from .scorers import Score

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    suite       TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    label       TEXT
);
CREATE TABLE IF NOT EXISTS results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    prompt_id     TEXT NOT NULL,
    model_id      TEXT NOT NULL,
    case_id       TEXT NOT NULL,
    output        TEXT NOT NULL,
    error         TEXT,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd      REAL,
    latency_ms    REAL NOT NULL,
    attempts      INTEGER NOT NULL,
    score         REAL NOT NULL,
    passed        INTEGER NOT NULL,
    rendered_prompt TEXT NOT NULL DEFAULT '',
    prompt_hash   TEXT NOT NULL DEFAULT '',
    tags          TEXT NOT NULL DEFAULT '[]',
    cached        INTEGER NOT NULL DEFAULT 0,
    UNIQUE (run_id, prompt_id, model_id, case_id)
);
CREATE TABLE IF NOT EXISTS scores (
    result_id INTEGER NOT NULL REFERENCES results(id) ON DELETE CASCADE,
    position  INTEGER NOT NULL,
    scorer    TEXT NOT NULL,
    value     REAL NOT NULL,
    passed    INTEGER NOT NULL,
    detail    TEXT NOT NULL,
    PRIMARY KEY (result_id, position)
);
CREATE INDEX IF NOT EXISTS idx_runs_suite ON runs (suite, id);
"""


@dataclass(frozen=True)
class RunInfo:
    id: int
    suite: str
    started_at: str
    label: str | None


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


_ADDED_COLUMNS = {
    "rendered_prompt": "TEXT NOT NULL DEFAULT ''",
    "prompt_hash": "TEXT NOT NULL DEFAULT ''",
    "tags": "TEXT NOT NULL DEFAULT '[]'",
    "cached": "INTEGER NOT NULL DEFAULT 0",
}


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a database was created."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(results)")}
    missing = [name for name in _ADDED_COLUMNS if name not in columns]
    for name in missing:
        conn.execute(f"ALTER TABLE results ADD COLUMN {name} {_ADDED_COLUMNS[name]}")
    if missing:
        conn.commit()


def save_run(path: str | Path, run: RunResult, label: str | None = None) -> int:
    with closing(connect(path)) as conn, conn:
        run_id = conn.execute(
            "INSERT INTO runs (suite, started_at, label) VALUES (?, ?, ?)",
            (run.suite, run.started_at, label),
        ).lastrowid
        for r in run.results:
            result_id = conn.execute(
                """INSERT INTO results (run_id, prompt_id, model_id, case_id, output, error,
                       input_tokens, output_tokens, cost_usd, latency_ms, attempts, score, passed,
                       rendered_prompt, prompt_hash, tags, cached)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    r.prompt_id,
                    r.model_id,
                    r.case_id,
                    r.output,
                    r.error,
                    r.input_tokens,
                    r.output_tokens,
                    r.cost_usd,
                    r.latency_ms,
                    r.attempts,
                    r.score,
                    int(r.passed),
                    r.rendered_prompt,
                    r.prompt_hash,
                    json.dumps(r.tags),
                    int(r.cached),
                ),
            ).lastrowid
            conn.executemany(
                "INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (result_id, i, s.scorer, s.value, int(s.passed), s.detail)
                    for i, s in enumerate(r.scores)
                ],
            )
    return int(run_id)


def list_runs(path: str | Path, suite: str | None = None) -> list[RunInfo]:
    query = "SELECT id, suite, started_at, label FROM runs"
    params: tuple[str, ...] = ()
    if suite:
        query += " WHERE suite = ?"
        params = (suite,)
    with closing(connect(path)) as conn:
        return [RunInfo(*row) for row in conn.execute(query + " ORDER BY id", params)]


@dataclass(frozen=True)
class RunStats:
    info: RunInfo
    results: int
    passed: int
    cached: int
    cost_usd: float | None
    """Sum of known costs; None when no result has a cost."""

    @property
    def accuracy(self) -> float:
        return self.passed / self.results if self.results else 0.0


def run_stats(path: str | Path, suite: str | None = None) -> list[RunStats]:
    """Per-run totals computed in SQL, for listing many runs without loading them."""
    query = """SELECT r.id, r.suite, r.started_at, r.label, COUNT(x.id),
                      COALESCE(SUM(x.passed), 0), COALESCE(SUM(x.cached), 0), SUM(x.cost_usd)
               FROM runs r LEFT JOIN results x ON x.run_id = r.id"""
    params: tuple[str, ...] = ()
    if suite:
        query += " WHERE r.suite = ?"
        params = (suite,)
    query += " GROUP BY r.id ORDER BY r.id"
    with closing(connect(path)) as conn:
        return [
            RunStats(RunInfo(*row[:4]), row[4], row[5], row[6], row[7])
            for row in conn.execute(query, params)
        ]


def latest_run_id(path: str | Path, suite: str | None = None) -> int | None:
    runs = list_runs(path, suite)
    return runs[-1].id if runs else None


def load_run(path: str | Path, run_id: int) -> RunResult:
    with closing(connect(path)) as conn:
        info = conn.execute("SELECT suite, started_at FROM runs WHERE id = ?", (run_id,)).fetchone()
        if info is None:
            raise KeyError(f"run {run_id} not found")
        rows = conn.execute(
            """SELECT id, prompt_id, model_id, case_id, output, error, input_tokens,
                      output_tokens, cost_usd, latency_ms, attempts, score, passed, rendered_prompt,
                      prompt_hash, tags, cached
               FROM results WHERE run_id = ? ORDER BY id""",
            (run_id,),
        ).fetchall()
        results = []
        for row in rows:
            scores = [
                Score(scorer, value, bool(passed), detail)
                for scorer, value, passed, detail in conn.execute(
                    "SELECT scorer, value, passed, detail FROM scores "
                    "WHERE result_id = ? ORDER BY position",
                    (row[0],),
                )
            ]
            results.append(
                CaseResult(
                    *row[1:11],
                    scores=scores,
                    score=row[11],
                    passed=bool(row[12]),
                    rendered_prompt=row[13],
                    prompt_hash=row[14],
                    tags=json.loads(row[15]),
                    cached=bool(row[16]),
                )
            )
    return RunResult(suite=info[0], started_at=info[1], results=results)
