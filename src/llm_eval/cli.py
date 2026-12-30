"""Command line for ``llm-eval``.

Commands: validate, run, runs, report, compare, gate, export, confusion, dashboard.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .cache import ResponseCache
from .config import load_suite
from .confusion import confusion_matrices, markdown_confusion
from .export import to_csv, to_json
from .report import (
    budget_failures,
    compare_runs,
    gate_failures,
    html_report,
    json_summary,
    markdown_comparison,
    markdown_summary,
    markdown_tag_summary,
    run_from_json,
    tag_breakdown,
)
from .runner import run_suite
from .scorers import SCORERS
from .store import latest_run_id, list_runs, load_run, run_stats, save_run

DEFAULT_DB = "runs/evals.db"


def _write(text: str, out: str | None) -> None:
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


KEYLESS_PROVIDERS = {"mock"}


def validate_problems(suite) -> list[str]:
    """Problems a suite would only hit at run time: unknown scorers, a judge-less llm_judge."""
    problems = []
    for case in suite.cases:
        for spec in suite.scorers_for(case):
            if spec.type == "llm_judge":
                if suite.judge is None:
                    problems.append(
                        f"case {case.id!r}: llm_judge scorer but the suite has no judge"
                    )
            elif spec.type not in SCORERS:
                problems.append(f"case {case.id!r}: unknown scorer {spec.type!r}")
    return sorted(set(problems))


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        suite = load_suite(args.suite)
    except Exception as exc:  # pydantic, YAML and IO errors all mean "invalid suite"
        print(f"invalid suite {args.suite}: {exc}", file=sys.stderr)
        return 2
    problems = validate_problems(suite)
    calls = len(suite.prompts) * len(suite.models) * len(suite.cases)
    keyed = sorted(m.id for m in suite.models if m.provider not in KEYLESS_PROVIDERS)
    tags = sorted({t for c in suite.cases for t in c.tags})
    lines = [
        f"suite {suite.name}: {len(suite.prompts)} prompts x {len(suite.models)} models "
        f"x {len(suite.cases)} cases = {calls} calls",
        f"offline models: {', '.join(m.id for m in suite.models if m.id not in keyed) or 'none'}",
        f"models needing an API key: {', '.join(keyed) or 'none'}",
        f"tags: {', '.join(tags) or 'none'}",
    ]
    lines += [f"problem: {p}" for p in problems]
    lines.append("FAIL" if problems else "OK")
    _write("\n".join(lines) + "\n", args.out)
    return 2 if problems else 0


def cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    if args.model:
        unknown = set(args.model) - {m.id for m in suite.models}
        if unknown:
            print(f"unknown model ids: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        suite = suite.model_copy(update={"models": [m for m in suite.models if m.id in args.model]})
    if args.tag or args.case:
        try:
            suite = suite.subset(tags=args.tag, case_ids=args.case)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    cache = ResponseCache(args.cache) if args.cache else None
    run = asyncio.run(run_suite(suite, cache=cache))
    run_id = save_run(args.db, run, label=args.label)
    print(f"saved run {run_id} ({len(run.results)} results) to {args.db}", file=sys.stderr)
    if cache is not None:
        print(cache_line(run), file=sys.stderr)
    _write(markdown_summary(run, title=f"{suite.name} (run {run_id})"), args.out)
    return 0


def cache_line(run) -> str:
    """One-line cache summary: hits out of results and the API cost they avoided."""
    hits = [r for r in run.results if r.cached]
    saved = sum(r.cost_usd or 0.0 for r in hits)
    return f"cache: {len(hits)}/{len(run.results)} hits, saved ${saved:.6f}"


def cmd_report(args: argparse.Namespace) -> int:
    run_id = args.run if args.run is not None else latest_run_id(args.db, args.suite)
    if run_id is None:
        print(f"no runs in {args.db}", file=sys.stderr)
        return 1
    run = load_run(args.db, run_id)
    if args.by_tag:
        if args.format == "json":
            text = json.dumps([asdict(t) for t in tag_breakdown(run)], indent=2) + "\n"
        else:
            text = markdown_tag_summary(run)
    elif args.format == "json":
        text = json_summary(run) + "\n"
    elif args.format == "html":
        text = html_report(run, title=f"{run.suite} (run {run_id})")
    else:
        text = markdown_summary(run)
    _write(text, args.out)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cmp = compare_runs(load_run(args.db, args.base), load_run(args.db, args.head))
    _write(markdown_comparison(cmp), args.out)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    baseline = run_from_json(Path(args.baseline).read_text(encoding="utf-8"))
    run_id = args.run if args.run is not None else latest_run_id(args.db, baseline.suite)
    if run_id is None:
        print(f"no run of suite {baseline.suite!r} in {args.db}", file=sys.stderr)
        return 2
    cmp = compare_runs(baseline, load_run(args.db, run_id))
    if not cmp.groups:
        print("no prompt/model groups in common with the baseline", file=sys.stderr)
        return 2
    failures = gate_failures(cmp, args.max_drop, args.alpha)
    rule = f"more than {args.max_drop:.0%} accuracy"
    if args.alpha is not None:
        rule += f" (McNemar p < {args.alpha:g})"
    verdict = (
        f"FAIL: {len(failures)} group(s) dropped {rule}"
        if failures
        else f"PASS: no group dropped {rule}"
    )
    budget = budget_failures(cmp, args.max_cost_increase, args.max_p95_ms)
    if budget:
        verdict += f"\n\nFAIL: {len(budget)} budget check(s)\n" + "".join(
            f"\n- {problem}" for problem in budget
        )
    _write(f"## Eval gate: {baseline.suite}\n\n{verdict}\n\n" + markdown_comparison(cmp), args.out)
    return 1 if failures or budget else 0


def cmd_export(args: argparse.Namespace) -> int:
    run_id = args.run if args.run is not None else latest_run_id(args.db, args.suite)
    if run_id is None:
        print(f"no runs in {args.db}", file=sys.stderr)
        return 1
    run = load_run(args.db, run_id)
    if args.format == "csv":
        text = to_csv(run)
    else:
        label = next((r.label for r in list_runs(args.db) if r.id == run_id), None)
        text = to_json(run, run_id=run_id, label=label) + "\n"
    _write(text, args.out)
    if args.out:
        print(f"exported run {run_id} ({len(run.results)} results) to {args.out}", file=sys.stderr)
    return 0


def cmd_confusion(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    run_id = args.run if args.run is not None else latest_run_id(args.db, suite.name)
    if run_id is None:
        print(f"no run of suite {suite.name!r} in {args.db}", file=sys.stderr)
        return 1
    try:
        matrices = confusion_matrices(load_run(args.db, run_id), suite)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.model:
        matrices = [m for m in matrices if m.model_id in args.model]
    if args.format == "json":
        payload = [
            {
                "prompt_id": m.prompt_id,
                "model_id": m.model_id,
                "labels": m.labels,
                "counts": [
                    {"expected": e, "predicted": p, "n": n}
                    for (e, p), n in sorted(m.counts.items())
                ],
                "macro_f1": m.macro_f1(),
                "per_label": [asdict(s) for s in m.label_stats()],
            }
            for m in matrices
        ]
        text = json.dumps(payload, indent=2) + "\n"
    else:
        text = f"## Confusion: {suite.name} (run {run_id})\n\n" + "\n".join(
            markdown_confusion(m) for m in matrices
        )
    _write(text, args.out)
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    stats = run_stats(args.db, args.suite)
    if args.last:
        stats = stats[-args.last :]
    if args.format == "json":
        payload = [
            {
                **asdict(s.info),
                "results": s.results,
                "passed": s.passed,
                "accuracy": s.accuracy,
                "cached": s.cached,
                "cost_usd": s.cost_usd,
            }
            for s in stats
        ]
        _write(json.dumps(payload, indent=2) + "\n", args.out)
        return 0
    lines = [
        "| run | suite | label | started | results | accuracy | cached | cost |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for s in stats:
        cost = "n/a" if s.cost_usd is None else f"${s.cost_usd:.4f}"
        lines.append(
            f"| {s.info.id} | {s.info.suite} | {s.info.label or ''} | {s.info.started_at} "
            f"| {s.results} | {s.accuracy:.0%} | {s.cached} | {cost} |"
        )
    _write("\n".join(lines) + "\n", args.out)
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    import os
    import subprocess

    app = Path(__file__).parent / "dashboard" / "app.py"
    env = {**os.environ, "LLM_EVAL_DB": args.db}
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port)]
    return subprocess.call(cmd, env=env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="check a suite file without calling any model")
    validate.add_argument("suite", help="path to the suite YAML")
    validate.add_argument("--out", help="write the report to this file instead of stdout")

    run = sub.add_parser("run", help="run a suite and store the results")
    run.add_argument("suite", help="path to the suite YAML")
    run.add_argument("--label", help="free-text label for this run, e.g. a git sha")
    run.add_argument(
        "--model", action="append", help="only run this model id (repeatable; default: all)"
    )
    run.add_argument("--tag", action="append", help="only cases with this tag (repeatable)")
    run.add_argument("--case", action="append", help="only this case id (repeatable)")
    run.add_argument(
        "--cache",
        metavar="PATH",
        help="SQLite response cache: reuse completions stored there and add new ones",
    )

    report = sub.add_parser("report", help="print the summary of a stored run")
    report.add_argument("--run", type=int, help="run id (default: latest)")
    report.add_argument("--suite", help="restrict 'latest' to this suite name")
    report.add_argument("--format", choices=["md", "json", "html"], default="md")
    report.add_argument(
        "--by-tag", action="store_true", help="accuracy per case tag instead of per group"
    )

    compare = sub.add_parser("compare", help="compare two stored runs")
    compare.add_argument("base", type=int)
    compare.add_argument("head", type=int)

    gate = sub.add_parser("gate", help="fail (exit 1) when accuracy drops vs a baseline JSON")
    gate.add_argument("baseline", help="baseline written by 'report --format json'")
    gate.add_argument("--run", type=int, help="run to check (default: latest of the suite)")
    gate.add_argument(
        "--max-drop", type=float, default=0.0, help="allowed accuracy drop per group, e.g. 0.05"
    )
    gate.add_argument(
        "--alpha",
        type=float,
        help="only fail on drops whose McNemar p-value is below this, e.g. 0.05",
    )
    gate.add_argument(
        "--max-cost-increase",
        type=float,
        help="fail when a group's total cost grows by more than this fraction, e.g. 0.1",
    )
    gate.add_argument(
        "--max-p95-ms", type=float, help="fail when a group's p95 latency exceeds this many ms"
    )

    export = sub.add_parser("export", help="export a stored run as CSV or JSON")
    export.add_argument("--run", type=int, help="run id (default: latest)")
    export.add_argument("--suite", help="restrict 'latest' to this suite name")
    export.add_argument("--format", choices=["csv", "json"], default="csv")

    confusion = sub.add_parser(
        "confusion", help="confusion matrix and per-label F1 for a label-style suite"
    )
    confusion.add_argument("suite", help="suite YAML that supplies the expected labels")
    confusion.add_argument("--run", type=int, help="run id (default: latest of the suite)")
    confusion.add_argument("--model", action="append", help="only this model id (repeatable)")
    confusion.add_argument("--format", choices=["md", "json"], default="md")

    runs = sub.add_parser("runs", help="list stored runs with size, accuracy and cost")
    runs.add_argument("--suite", help="only runs of this suite")
    runs.add_argument("--last", type=int, help="only the N most recent runs")
    runs.add_argument("--format", choices=["md", "json"], default="md")

    dashboard = sub.add_parser("dashboard", help="open the Streamlit dashboard")
    dashboard.add_argument("--db", default=DEFAULT_DB, help=f"SQLite path (default {DEFAULT_DB})")
    dashboard.add_argument("--port", type=int, default=8501)

    for p in (run, report, compare, gate, export, confusion, runs):
        p.add_argument("--db", default=DEFAULT_DB, help=f"SQLite path (default {DEFAULT_DB})")
        p.add_argument("--out", help="write the report to this file instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "validate": cmd_validate,
        "run": cmd_run,
        "report": cmd_report,
        "compare": cmd_compare,
        "gate": cmd_gate,
        "export": cmd_export,
        "confusion": cmd_confusion,
        "runs": cmd_runs,
        "dashboard": cmd_dashboard,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
