import asyncio
import json

from conftest import make_suite

from llm_eval.report import compare_runs, json_summary, markdown_comparison, markdown_summary
from llm_eval.runner import run_suite


def run(**overrides):
    return asyncio.run(run_suite(make_suite(**overrides)))


def test_markdown_summary_ranks_best_group_first():
    lines = markdown_summary(run()).splitlines()
    assert lines[0] == "## tickets"
    assert lines[4].startswith("| long | good | 100% (2/2)") or lines[4].startswith(
        "| short | good | 100% (2/2)"
    )
    assert lines[-1].endswith("| 0 |")
    assert "n/a" in markdown_summary(run())  # unpriced model


def test_json_summary_is_serialisable_and_complete():
    data = json.loads(json_summary(run()))
    assert data["suite"] == "tickets"
    assert len(data["results"]) == 8
    assert data["results"][0]["scores"][0]["scorer"] == "exact_match"


def test_compare_detects_regressions_and_fixes():
    base = run()
    head = run(
        models=[
            {"id": "good", "provider": "mock", "model": "mock-good", "params": {"default": "bug"}},
            {"id": "lazy", "provider": "mock", "model": "mock-lazy", "params": {"default": "bug"}},
        ]
    )
    cmp = compare_runs(base, head)
    assert ("short", "good", "c1") in cmp.regressed
    assert ("short", "lazy", "c2") in cmp.fixed
    good = next(g for g in cmp.groups if (g.prompt_id, g.model_id) == ("short", "good"))
    assert good.delta == -0.5
    assert "Regressed cases: 2, fixed cases: 2" in markdown_comparison(cmp)


def test_compare_ignores_groups_missing_from_base():
    base = run(models=[{"id": "lazy", "provider": "mock", "model": "m", "params": {}}])
    cmp = compare_runs(base, run())
    assert {g.model_id for g in cmp.groups} == {"lazy"}


def test_baseline_json_without_prompt_hash_still_loads():
    import json

    from llm_eval.report import run_from_json

    data = {
        "suite": "s",
        "started_at": "2026-01-01T00:00:00+00:00",
        "results": [
            {
                "prompt_id": "p",
                "model_id": "m",
                "case_id": "c",
                "output": "x",
                "error": None,
                "input_tokens": 1,
                "output_tokens": 1,
                "cost_usd": None,
                "latency_ms": 1.0,
                "attempts": 1,
                "scores": [],
                "score": 1.0,
                "passed": True,
                "rendered_prompt": "",
            }
        ],
    }
    run = run_from_json(json.dumps(data))
    assert run.results[0].prompt_hash == ""


def test_compare_flags_prompts_whose_text_changed():
    base = run()
    head = run(
        prompts=[
            {"id": "short", "template": "Label this ticket: {text}"},
            {"id": "long", "template": "You triage tickets. Label: {text}"},
        ]
    )
    cmp = compare_runs(base, head)
    assert [p for p, _, _ in cmp.changed_prompts] == ["short"]
    _, old, new = cmp.changed_prompts[0]
    assert old != new and len(new) == 12
    text = markdown_comparison(cmp)
    assert "Prompts changed since base" in text
    assert f"- short: `{old}` -> `{new}`" in text
    assert "Prompts changed" not in markdown_comparison(compare_runs(base, run()))


def test_compare_ignores_baselines_without_prompt_hashes():
    base = run()
    for r in base.results:
        r.prompt_hash = ""
    assert compare_runs(base, run()).changed_prompts == []


def test_compare_counts_flips_and_tests_them_per_group():
    base = run()
    head = run(
        models=[
            {"id": "good", "provider": "mock", "model": "mock-good", "params": {"default": "bug"}},
            {"id": "lazy", "provider": "mock", "model": "mock-lazy", "params": {"default": "bug"}},
        ]
    )
    groups = {(g.prompt_id, g.model_id): g for g in compare_runs(base, head).groups}
    good = groups[("short", "good")]
    assert (good.regressed, good.fixed) == (1, 0)
    assert good.p_value == 1.0  # one flip out of two cases is not evidence
    lazy = groups[("short", "lazy")]
    assert (lazy.regressed, lazy.fixed) == (0, 1)
    assert "| 1/0 | 1.000 |" in markdown_comparison(compare_runs(base, head))


def test_compare_adds_a_paired_bootstrap_ci_for_each_delta():
    base = run()
    head = run(
        models=[
            {"id": "good", "provider": "mock", "model": "mock-good", "params": {"default": "x"}},
            {"id": "lazy", "provider": "mock", "model": "mock-lazy", "params": {"default": "x"}},
        ]
    )
    cmp = compare_runs(base, head)
    groups = {(g.prompt_id, g.model_id): g for g in cmp.groups}
    good = groups[("short", "good")]  # both cases regressed: the delta is certain
    assert (good.delta, good.delta_ci_low, good.delta_ci_high) == (-1.0, -1.0, -1.0)
    lazy = groups[("short", "lazy")]  # failed before and after
    assert (lazy.delta_ci_low, lazy.delta_ci_high) == (0.0, 0.0)
    assert "| -100% | -100% to -100% |" in markdown_comparison(cmp)


def test_tag_breakdown_counts_each_tag_and_untagged_cases():
    from llm_eval.report import UNTAGGED, markdown_tag_summary, tag_breakdown

    cases = [
        {
            "id": "c1",
            "vars": {"text": "I want a refund"},
            "expected": "billing",
            "tags": ["a", "b"],
        },
        {"id": "c2", "vars": {"text": "App crashes"}, "expected": "bug", "tags": ["a"]},
        {"id": "c3", "vars": {"text": "Hello"}, "expected": "billing"},
    ]
    result = run(cases=cases)
    rows = {(t.prompt_id, t.model_id, t.tag): t for t in tag_breakdown(result)}
    good_a = rows[("short", "good", "a")]
    assert (good_a.passed, good_a.cases) == (2, 2)
    assert rows[("short", "good", "b")].cases == 1
    assert rows[("short", "good", UNTAGGED)].accuracy == 0.0
    assert "| short | good | a | 100% (2/2) |" in markdown_tag_summary(result)


def test_html_report_is_self_contained_and_escapes_output():
    from llm_eval.report import html_report

    result = run()
    bad = next(r for r in result.results if not r.passed)
    bad.output = "<script>alert(1)</script>"
    page = html_report(result, title="tickets & co")
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert "<title>tickets &amp; co</title>" in page
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "src=" not in page and "href=" not in page  # no external assets
    failed = sum(not r.passed for r in result.results)
    assert f"Failed cases ({failed})" in page and page.count("<details>") == failed
