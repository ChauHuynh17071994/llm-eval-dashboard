"""Markdown / JSON reports for a run and run-to-run comparisons."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field

from .runner import CaseResult, RunResult
from .scorers import Score
from .stats import mcnemar_exact, paired_bootstrap_delta, wilson_interval


def _cost(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def markdown_summary(run: RunResult, title: str | None = None) -> str:
    lines = [
        f"## {title or run.suite}",
        "",
        "| prompt | model | accuracy | 95% CI | mean score | cost | p50 ms | p95 ms | errors |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = sorted(run.summary(), key=lambda s: (-s.accuracy, -s.mean_score, s.model_id))
    for s in rows:
        lines.append(
            f"| {s.prompt_id} | {s.model_id} | {s.accuracy:.0%} ({s.passed}/{s.cases}) "
            f"| {s.ci_low:.0%}–{s.ci_high:.0%} | {s.mean_score:.3f} | {_cost(s.cost_usd)} "
            f"| {s.p50_latency_ms:.0f} "
            f"| {s.p95_latency_ms:.0f} | {s.errors} |"
        )
    return "\n".join(lines) + "\n"


UNTAGGED = "(untagged)"


@dataclass(frozen=True)
class TagSummary:
    prompt_id: str
    model_id: str
    tag: str
    cases: int
    passed: int
    accuracy: float
    ci_low: float
    ci_high: float


def tag_breakdown(run: RunResult) -> list[TagSummary]:
    """Accuracy per tag per prompt/model group. A case with several tags counts in each."""
    buckets: dict[tuple[str, str, str], list[bool]] = {}
    for r in run.results:
        for tag in r.tags or [UNTAGGED]:
            buckets.setdefault((r.prompt_id, r.model_id, tag), []).append(r.passed)
    out = []
    for (prompt_id, model_id, tag), passes in sorted(buckets.items()):
        passed = sum(passes)
        low, high = wilson_interval(passed, len(passes))
        out.append(
            TagSummary(
                prompt_id, model_id, tag, len(passes), passed, passed / len(passes), low, high
            )
        )
    return out


def markdown_tag_summary(run: RunResult, title: str | None = None) -> str:
    lines = [
        f"## {title or run.suite}: accuracy by tag",
        "",
        "| prompt | model | tag | accuracy | 95% CI |",
        "|---|---|---|---:|---:|",
    ]
    for t in tag_breakdown(run):
        lines.append(
            f"| {t.prompt_id} | {t.model_id} | {t.tag} | {t.accuracy:.0%} ({t.passed}/{t.cases}) "
            f"| {t.ci_low:.0%}–{t.ci_high:.0%} |"
        )
    return "\n".join(lines) + "\n"


_HTML_STYLE = """
body{font:14px/1.45 system-ui,sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem}
body{color:#1f2328}
h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #d0d7de;padding:.35rem .6rem}
th{background:#f6f8fa;text-align:left}td.n{text-align:right;font-variant-numeric:tabular-nums}
details{margin:.4rem 0;border:1px solid #d0d7de;border-radius:6px;padding:.4rem .7rem}
pre{white-space:pre-wrap;background:#f6f8fa;padding:.5rem;border-radius:4px}
.fail{color:#cf222e}.muted{color:#656d76}
"""


def html_report(run: RunResult, title: str | None = None) -> str:
    """Self-contained HTML page: group summary plus every failed case with prompt and output.

    No scripts or external assets, so it can be attached to a CI run or emailed.
    All model output is escaped.
    """
    esc = html.escape
    heading = esc(title or run.suite)
    rows = sorted(run.summary(), key=lambda s: (-s.accuracy, -s.mean_score, s.model_id))
    body = [
        f"<h1>{heading}</h1>",
        f'<p class="muted">started {esc(run.started_at)} &middot; {len(run.results)} results</p>',
        "<table><tr><th>prompt</th><th>model</th><th>accuracy</th><th>95% CI</th>"
        "<th>mean score</th><th>cost</th><th>p50 ms</th><th>p95 ms</th><th>errors</th></tr>",
    ]
    for s in rows:
        body.append(
            f"<tr><td>{esc(s.prompt_id)}</td><td>{esc(s.model_id)}</td>"
            f'<td class="n">{s.accuracy:.0%} ({s.passed}/{s.cases})</td>'
            f'<td class="n">{s.ci_low:.0%}–{s.ci_high:.0%}</td>'
            f'<td class="n">{s.mean_score:.3f}</td><td class="n">{_cost(s.cost_usd)}</td>'
            f'<td class="n">{s.p50_latency_ms:.0f}</td><td class="n">{s.p95_latency_ms:.0f}</td>'
            f'<td class="n">{s.errors}</td></tr>'
        )
    body.append("</table>")
    failed = [r for r in run.results if not r.passed]
    body.append(f"<h2>Failed cases ({len(failed)})</h2>")
    if not failed:
        body.append("<p>Every case passed.</p>")
    for r in failed:
        details = "".join(
            f"<li>{esc(sc.scorer)}: {sc.value:.2f} {esc(sc.detail)}</li>" for sc in r.scores
        )
        error = f'<p class="fail">error: {esc(r.error)}</p>' if r.error else ""
        body.append(
            f"<details><summary>{esc(r.prompt_id)} / {esc(r.model_id)} / "
            f'<b>{esc(r.case_id)}</b> <span class="fail">score {r.score:.2f}</span></summary>'
            f"{error}<p>Prompt</p><pre>{esc(r.rendered_prompt)}</pre>"
            f"<p>Output</p><pre>{esc(r.output)}</pre><ul>{details}</ul></details>"
        )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        f"<title>{heading}</title><style>{_HTML_STYLE}</style></head><body>"
        + "\n".join(body)
        + "</body></html>\n"
    )


def json_summary(run: RunResult) -> str:
    return json.dumps(
        {
            "suite": run.suite,
            "started_at": run.started_at,
            "summary": [asdict(s) for s in run.summary()],
            "results": [asdict(r) for r in run.results],
        },
        indent=2,
    )


def run_from_json(text: str) -> RunResult:
    """Rebuild a run from ``json_summary`` output (e.g. a committed baseline file)."""
    data = json.loads(text)
    results = []
    for row in data["results"]:
        scores = [Score(**s) for s in row.pop("scores")]
        results.append(CaseResult(**row, scores=scores))
    return RunResult(suite=data["suite"], started_at=data["started_at"], results=results)


@dataclass(frozen=True)
class GroupDelta:
    prompt_id: str
    model_id: str
    base_accuracy: float
    head_accuracy: float
    regressed: int = 0
    fixed: int = 0
    p_value: float = 1.0
    """Exact McNemar p-value over the paired cases of this group."""
    base_cost_usd: float | None = None
    head_cost_usd: float | None = None
    head_p95_latency_ms: float = 0.0
    delta_ci_low: float = 0.0
    delta_ci_high: float = 0.0
    """Paired bootstrap 95% CI of the accuracy delta over cases present in both runs."""

    @property
    def cost_increase(self) -> float | None:
        """Relative cost change (0.1 = 10% more expensive); None when a cost is unknown."""
        if self.base_cost_usd is None or self.head_cost_usd is None:
            return None
        if self.base_cost_usd == 0:
            return 0.0 if self.head_cost_usd == 0 else float("inf")
        return self.head_cost_usd / self.base_cost_usd - 1

    @property
    def delta(self) -> float:
        return self.head_accuracy - self.base_accuracy


@dataclass(frozen=True)
class Comparison:
    groups: list[GroupDelta]
    regressed: list[tuple[str, str, str]]
    """(prompt, model, case) that passed in base and fail in head."""
    fixed: list[tuple[str, str, str]]
    changed_prompts: list[tuple[str, str, str]] = field(default_factory=list)
    """(prompt, base hash, head hash) for prompts whose text changed between the runs."""


def _prompt_hashes(run: RunResult) -> dict[str, str]:
    return {r.prompt_id: r.prompt_hash for r in run.results if r.prompt_hash}


def compare_runs(base: RunResult, head: RunResult) -> Comparison:
    base_groups = {(s.prompt_id, s.model_id): s for s in base.summary()}
    base_pass = {(r.prompt_id, r.model_id, r.case_id): r.passed for r in base.results}
    regressed, fixed = [], []
    for r in head.results:
        key = (r.prompt_id, r.model_id, r.case_id)
        if key not in base_pass:
            continue
        if base_pass[key] and not r.passed:
            regressed.append(key)
        elif not base_pass[key] and r.passed:
            fixed.append(key)
    groups = []
    for s in head.summary():
        group = (s.prompt_id, s.model_id)
        if group not in base_groups:
            continue
        b = sum(1 for key in regressed if key[:2] == group)
        c = sum(1 for key in fixed if key[:2] == group)
        pairs = [
            (base_pass[(r.prompt_id, r.model_id, r.case_id)], r.passed)
            for r in head.results
            if (r.prompt_id, r.model_id) == group
            and (r.prompt_id, r.model_id, r.case_id) in base_pass
        ]
        ci_low, ci_high = paired_bootstrap_delta(pairs)
        groups.append(
            GroupDelta(
                s.prompt_id,
                s.model_id,
                base_groups[group].accuracy,
                s.accuracy,
                b,
                c,
                mcnemar_exact(b, c),
                base_cost_usd=base_groups[group].cost_usd,
                head_cost_usd=s.cost_usd,
                head_p95_latency_ms=s.p95_latency_ms,
                delta_ci_low=ci_low,
                delta_ci_high=ci_high,
            )
        )
    base_hashes, head_hashes = _prompt_hashes(base), _prompt_hashes(head)
    changed = [
        (prompt_id, base_hashes[prompt_id], head_hash)
        for prompt_id, head_hash in sorted(head_hashes.items())
        if prompt_id in base_hashes and base_hashes[prompt_id] != head_hash
    ]
    return Comparison(groups, regressed, fixed, changed)


def markdown_comparison(cmp: Comparison) -> str:
    lines = [
        "| prompt | model | base | head | delta | delta 95% CI | flips (-/+) | p (McNemar) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in cmp.groups:
        lines.append(
            f"| {g.prompt_id} | {g.model_id} | {g.base_accuracy:.0%} | {g.head_accuracy:.0%} "
            f"| {g.delta:+.0%} | {g.delta_ci_low:+.0%} to {g.delta_ci_high:+.0%} "
            f"| {g.regressed}/{g.fixed} | {g.p_value:.3f} |"
        )
    lines += ["", f"Regressed cases: {len(cmp.regressed)}, fixed cases: {len(cmp.fixed)}"]
    lines += [f"- regressed: {p} / {m} / {c}" for p, m, c in cmp.regressed]
    if cmp.changed_prompts:
        lines += ["", "Prompts changed since base (deltas mix prompt and model effects):"]
        lines += [f"- {p}: `{old}` -> `{new}`" for p, old, new in cmp.changed_prompts]
    return "\n".join(lines) + "\n"


def gate_failures(cmp: Comparison, max_drop: float, alpha: float | None = None) -> list[GroupDelta]:
    """Groups whose accuracy fell by more than ``max_drop`` (0.05 = five points).

    With ``alpha`` a drop only counts when its McNemar p-value is below it, so
    a couple of noisy flips on a small suite do not fail the build.
    """
    return [
        g for g in cmp.groups if g.delta < -max_drop - 1e-9 and (alpha is None or g.p_value < alpha)
    ]


def budget_failures(
    cmp: Comparison,
    max_cost_increase: float | None = None,
    max_p95_ms: float | None = None,
) -> list[str]:
    """Human-readable budget violations per group.

    ``max_cost_increase`` is relative to the baseline (0.1 = 10% more); groups
    with an unknown cost are skipped. ``max_p95_ms`` is an absolute ceiling on
    the head run's p95 latency.
    """
    problems = []
    for g in cmp.groups:
        increase = g.cost_increase
        over_budget = (
            max_cost_increase is not None
            and increase is not None
            and increase > max_cost_increase + 1e-9
        )
        if over_budget:
            problems.append(
                f"{g.prompt_id} / {g.model_id}: cost ${g.base_cost_usd:.4f} -> "
                f"${g.head_cost_usd:.4f} (+{increase:.0%}, allowed +{max_cost_increase:.0%})"
            )
        if max_p95_ms is not None and g.head_p95_latency_ms > max_p95_ms:
            problems.append(
                f"{g.prompt_id} / {g.model_id}: p95 latency {g.head_p95_latency_ms:.0f} ms "
                f"> {max_p95_ms:.0f} ms"
            )
    return problems
