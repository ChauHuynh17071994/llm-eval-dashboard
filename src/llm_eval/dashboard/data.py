"""Table builders for the dashboard (no Streamlit import)."""

from __future__ import annotations

from typing import Any

from ..report import compare_runs
from ..runner import RunResult


def run_tags(run: RunResult) -> list[str]:
    """Sorted distinct case tags in a run."""
    return sorted({t for r in run.results for t in r.tags})


def filter_by_tag(run: RunResult, tag: str | None) -> RunResult:
    """The run restricted to results whose case has ``tag`` (the run itself for None)."""
    if not tag:
        return run
    return RunResult(
        suite=run.suite,
        started_at=run.started_at,
        results=[r for r in run.results if tag in r.tags],
    )


def leaderboard(run: RunResult) -> list[dict[str, Any]]:
    """One row per prompt/model, best accuracy first, cheaper first on ties.

    ``pareto`` marks groups no other group beats on both accuracy and cost.
    """
    rows = []
    for s in run.summary():
        rows.append(
            {
                "prompt": s.prompt_id,
                "model": s.model_id,
                "accuracy": s.accuracy,
                "mean_score": s.mean_score,
                "cost_usd": s.cost_usd,
                "cost_per_1k_cases": None if s.cost_usd is None else s.cost_usd / s.cases * 1000,
                "p50_ms": s.p50_latency_ms,
                "p95_ms": s.p95_latency_ms,
                "errors": s.errors,
                "cases": s.cases,
            }
        )
    rows.sort(key=lambda r: (-r["accuracy"], -r["mean_score"], _cost_key(r["cost_usd"])))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        row["pareto"] = not any(_dominates(other, row) for other in rows if other is not row)
    return rows


def _cost_key(cost: float | None) -> float:
    return float("inf") if cost is None else cost


def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["cost_usd"] is None or b["cost_usd"] is None:
        return False
    better_or_equal = a["accuracy"] >= b["accuracy"] and a["cost_usd"] <= b["cost_usd"]
    strictly = a["accuracy"] > b["accuracy"] or a["cost_usd"] < b["cost_usd"]
    return better_or_equal and strictly


def diff_rows(
    base: RunResult, head: RunResult
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-group accuracy deltas and the cases whose pass/fail flipped, regressions first."""
    cmp = compare_runs(base, head)
    groups = [
        {
            "prompt": g.prompt_id,
            "model": g.model_id,
            "base_accuracy": g.base_accuracy,
            "head_accuracy": g.head_accuracy,
            "delta": g.delta,
        }
        for g in sorted(cmp.groups, key=lambda g: g.delta)
    ]
    base_by_key = {(r.prompt_id, r.model_id, r.case_id): r for r in base.results}
    head_by_key = {(r.prompt_id, r.model_id, r.case_id): r for r in head.results}
    cases = []
    for status, keys in (("regressed", cmp.regressed), ("fixed", cmp.fixed)):
        for key in keys:
            b, h = base_by_key[key], head_by_key[key]
            cases.append(
                {
                    "status": status,
                    "prompt": key[0],
                    "model": key[1],
                    "case": key[2],
                    "base_output": b.output,
                    "head_output": h.output,
                    "head_detail": "; ".join(s.detail for s in h.scores if s.detail),
                }
            )
    return groups, cases


def case_rows(
    run: RunResult,
    *,
    prompt: str | None = None,
    model: str | None = None,
    failed_only: bool = False,
) -> list[dict[str, Any]]:
    """Flat per-case table for the drilldown, optionally filtered."""
    rows = []
    for r in run.results:
        if (prompt and r.prompt_id != prompt) or (model and r.model_id != model):
            continue
        if failed_only and r.passed:
            continue
        rows.append(
            {
                "prompt": r.prompt_id,
                "model": r.model_id,
                "case": r.case_id,
                "passed": r.passed,
                "score": r.score,
                "output": r.output,
                "latency_ms": r.latency_ms,
                "cost_usd": r.cost_usd,
                "error": r.error,
                "tags": ", ".join(r.tags),
                "cached": r.cached,
            }
        )
    return rows
