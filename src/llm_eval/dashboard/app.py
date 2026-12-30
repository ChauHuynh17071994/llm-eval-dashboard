"""Streamlit dashboard: ``llm-eval dashboard`` or ``streamlit run src/llm_eval/dashboard/app.py``.

The database path comes from ``LLM_EVAL_DB`` (default ``runs/evals.db``).
"""

from __future__ import annotations

import os

import streamlit as st

from llm_eval.dashboard.data import case_rows, diff_rows, filter_by_tag, leaderboard, run_tags
from llm_eval.store import list_runs, load_run

DB = os.environ.get("LLM_EVAL_DB", "runs/evals.db")

st.set_page_config(page_title="LLM eval dashboard", layout="wide")
st.title("LLM eval dashboard")

runs = list_runs(DB)
if not runs:
    st.info(f"No runs in `{DB}` yet. Run `llm-eval run examples/support_tickets.yaml` first.")
    st.stop()

suites = sorted({r.suite for r in runs})
suite = st.sidebar.selectbox("Suite", suites)
suite_runs = [r for r in runs if r.suite == suite][::-1]
run_info = st.sidebar.selectbox(
    "Run",
    suite_runs,
    format_func=lambda r: f"#{r.id} · {r.started_at}" + (f" · {r.label}" if r.label else ""),
)
run = load_run(DB, run_info.id)
tags = run_tags(run)
tag_filter = None
if tags:
    picked_tag = st.sidebar.selectbox("Tag", ["all", *tags])
    tag_filter = None if picked_tag == "all" else picked_tag
    run = filter_by_tag(run, tag_filter)

tab_board, tab_diff, tab_cases = st.tabs(["Leaderboard", "Compare runs", "Cases"])

with tab_board:
    scope = f" · tag {tag_filter}" if tag_filter else ""
    st.subheader(f"Leaderboard · {suite} · run #{run_info.id}{scope}")
    rows = leaderboard(run)
    best = rows[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Best accuracy", f"{best['accuracy']:.0%}", f"{best['prompt']} / {best['model']}")
    c2.metric("Cases per group", best["cases"])
    c3.metric("Groups", len(rows))

    st.dataframe(
        rows,
        column_order=[
            "rank",
            "prompt",
            "model",
            "accuracy",
            "mean_score",
            "cost_usd",
            "cost_per_1k_cases",
            "p50_ms",
            "p95_ms",
            "errors",
            "pareto",
        ],
        column_config={
            "accuracy": st.column_config.ProgressColumn("accuracy", min_value=0, max_value=1),
            "mean_score": st.column_config.NumberColumn(format="%.3f"),
            "cost_usd": st.column_config.NumberColumn("cost (USD)", format="$%.4f"),
            "cost_per_1k_cases": st.column_config.NumberColumn("$ / 1k cases", format="$%.2f"),
            "p50_ms": st.column_config.NumberColumn("p50 ms", format="%.0f"),
            "p95_ms": st.column_config.NumberColumn("p95 ms", format="%.0f"),
            "pareto": st.column_config.CheckboxColumn(
                "Pareto", help="No group is both cheaper and more accurate"
            ),
        },
        hide_index=True,
        use_container_width=True,
    )

    priced = [r for r in rows if r["cost_usd"] is not None]
    if priced:
        st.caption("Accuracy vs. cost per 1k cases (priced groups only)")
        st.scatter_chart(
            [{**r, "group": f"{r['prompt']} / {r['model']}"} for r in priced],
            x="cost_per_1k_cases",
            y="accuracy",
            color="group",
        )

with tab_diff:
    older = [r for r in suite_runs if r.id != run_info.id]
    if not older:
        st.info("Only one run of this suite so far. Run it again to compare.")
    else:
        base_info = st.selectbox(
            "Baseline run",
            older,
            format_func=lambda r: (
                f"#{r.id} · {r.started_at}" + (f" · {r.label}" if r.label else "")
            ),
        )
        groups, cases = diff_rows(filter_by_tag(load_run(DB, base_info.id), tag_filter), run)
        st.subheader(f"Run #{base_info.id} → #{run_info.id}")
        regressed = sum(c["status"] == "regressed" for c in cases)
        d1, d2 = st.columns(2)
        d1.metric("Regressed cases", regressed)
        d2.metric("Fixed cases", len(cases) - regressed)
        st.dataframe(
            groups,
            column_config={
                "base_accuracy": st.column_config.NumberColumn("base", format="percent"),
                "head_accuracy": st.column_config.NumberColumn("head", format="percent"),
                "delta": st.column_config.NumberColumn("delta", format="percent"),
            },
            hide_index=True,
            use_container_width=True,
        )
        if cases:
            st.dataframe(cases, hide_index=True, use_container_width=True)

with tab_cases:
    f1, f2, f3 = st.columns(3)
    prompt_filter = f1.selectbox("Prompt", ["all", *sorted({r.prompt_id for r in run.results})])
    model_filter = f2.selectbox("Model", ["all", *sorted({r.model_id for r in run.results})])
    failed_only = f3.toggle("Failed only")
    rows = case_rows(
        run,
        prompt=None if prompt_filter == "all" else prompt_filter,
        model=None if model_filter == "all" else model_filter,
        failed_only=failed_only,
    )
    st.caption(f"{len(rows)} result(s)")
    st.dataframe(rows, hide_index=True, use_container_width=True)
    if rows:
        labels = [f"{r['prompt']} / {r['model']} / {r['case']}" for r in rows]
        choice = st.selectbox("Inspect", range(len(rows)), format_func=lambda i: labels[i])
        picked = rows[choice]
        detail = next(
            r
            for r in run.results
            if (r.prompt_id, r.model_id, r.case_id)
            == (picked["prompt"], picked["model"], picked["case"])
        )
        left, right = st.columns(2)
        left.markdown("**Prompt sent**")
        left.code(detail.rendered_prompt or "(not recorded)", language=None)
        right.markdown("**Model output**")
        right.code(detail.output or detail.error or "(empty)", language=None)
        st.dataframe(
            [
                {"scorer": s.scorer, "value": s.value, "passed": s.passed, "detail": s.detail}
                for s in detail.scores
            ],
            hide_index=True,
            use_container_width=True,
        )
