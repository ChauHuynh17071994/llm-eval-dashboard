"""Table builders for the dashboard (no Streamlit import)."""

from __future__ import annotations

from typing import Any

from ..runner import RunResult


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
