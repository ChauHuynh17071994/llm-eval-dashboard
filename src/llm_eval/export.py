"""Export stored results for analysis outside the tool (spreadsheets, pandas, BI).

CSV has one row per (prompt, model, case) result with per-scorer columns
flattened as ``score.<scorer>``. JSON keeps the full records, including every
scorer's detail, plus the run metadata.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict

from .runner import RunResult

CSV_COLUMNS = [
    "suite",
    "started_at",
    "prompt_id",
    "prompt_hash",
    "model_id",
    "case_id",
    "tags",
    "passed",
    "score",
    "output",
    "error",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_ms",
    "attempts",
]


def _scorer_columns(run: RunResult) -> list[str]:
    names: list[str] = []
    for r in run.results:
        for s in r.scores:
            if s.scorer not in names:
                names.append(s.scorer)
    return [f"score.{name}" for name in names]


def to_csv(run: RunResult) -> str:
    """One row per result. Missing values (no cost, no scorer) are empty cells."""
    scorer_cols = _scorer_columns(run)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS + scorer_cols, lineterminator="\n")
    writer.writeheader()
    for r in run.results:
        row = {
            "suite": run.suite,
            "started_at": run.started_at,
            "prompt_id": r.prompt_id,
            "prompt_hash": r.prompt_hash,
            "model_id": r.model_id,
            "case_id": r.case_id,
            "tags": ";".join(r.tags),
            "passed": int(r.passed),
            "score": round(r.score, 6),
            "output": r.output,
            "error": r.error or "",
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "cost_usd": "" if r.cost_usd is None else r.cost_usd,
            "latency_ms": round(r.latency_ms, 3),
            "attempts": r.attempts,
        }
        for s in r.scores:
            row[f"score.{s.scorer}"] = s.value
        writer.writerow(row)
    return buf.getvalue()


def to_json(run: RunResult, run_id: int | None = None, label: str | None = None) -> str:
    """Full records with run metadata; ``scores`` keeps each scorer's detail."""
    return json.dumps(
        {
            "run_id": run_id,
            "label": label,
            "suite": run.suite,
            "started_at": run.started_at,
            "results": [asdict(r) for r in run.results],
        },
        indent=2,
        ensure_ascii=False,
    )
