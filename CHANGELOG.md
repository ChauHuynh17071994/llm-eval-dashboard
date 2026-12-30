# Changelog

## 0.5.0 — 2026-12-30

Cost control and day-to-day workflow.

- SQLite response cache (`run --cache PATH`) keyed by a sha256 of provider, params, model, rendered prompt, sampling settings and case. Failed calls are not cached; the original latency is kept. Results record whether they were cached (database migrated in place). Measured: second offline support-ticket run 80/80 hits with identical scores.
- `run --tag` / `--case` to evaluate a subset of a suite.
- `llm-eval runs` lists stored runs with size, accuracy, cached results and cost.
- `llm-eval validate` checks a suite (schema, scorers, judge) and prints its call count and which models need an API key.
- Seeded paired bootstrap 95% CI of the accuracy delta in `compare` and `gate` reports.
- `report --format html`: self-contained page with the summary and every failed case.
- Dashboard: sidebar tag filter for the leaderboard, run diff and case table.
- CI validates the example suites, checks a cached re-run hits every result and uploads an HTML report.

## 0.4.0 — 2026-12-26

Statistics, slicing and budget gates.

- Wilson 95% confidence interval on every group's accuracy in reports.
- `compare` and `gate` count regressed/fixed cases per group and add an exact McNemar p-value; `gate --alpha` fails only on significant drops.
- Case tags are stored with every result (old databases migrate in place, old baselines still load) and exported in CSV; `report --by-tag` gives accuracy and a CI per tag.
- Support-ticket suite tagged explicit / implicit / overlap; baseline regenerated (accuracies unchanged). Measured: keyword baseline 92% on explicit tickets, 50% on implicit, 33% on overlap.
- `llm-eval confusion` for label-style suites: confusion matrix, per-label precision/recall/F1 and macro F1 (keyword baseline: 0.76).
- `gate --max-cost-increase` and `--max-p95-ms` budget checks.
- `similarity` scorer (difflib ratio with a threshold).
- CI publishes tag slices and the confusion matrix and gates the offline suites on cost.

## 0.3.0 — 2026-12-04

Versioning, export and packaging.

- Prompt content hashes (sha256 of system + template, 12 chars) stored with every result; old databases are migrated in place and older baseline JSON still loads.
- `compare` and `gate` list prompts whose text changed between the runs.
- Baselines regenerated with prompt hashes (accuracies unchanged).
- `llm-eval export --format csv|json` for one row per result or full records.
- Dockerfile (non-root, CLI + dashboard, example suites and baselines included); CI builds the image, runs an offline suite and gate in it and health-checks the dashboard.

## 0.2.0 — 2026-12-03

Dashboard and CI gate.

- Streamlit dashboard: leaderboard with cost and p50/p95 latency, run-to-run diff of regressed and fixed cases, per-case drilldown with the rendered prompt, output and scorer details.
- `llm-eval gate` fails when a prompt/model group loses more accuracy than allowed vs a committed baseline JSON; CI gates the offline example suites.
- Example GitHub Action that gates a suite on pull requests and posts the report as a comment.

## 0.1.0 — 2026-12-03

Eval engine.

- YAML suite format validated with pydantic: prompts, models, cases, scorers, pricing, judge.
- Providers: Anthropic Messages API and an offline mock (keyword rules, regex extraction, simulated latency and failures).
- Retries with exponential backoff on transient errors; per-call latency and token usage.
- Cost per call from the suite price table (unpriced models report `n/a`).
- Scorers: exact_match, contains, regex, json_schema, json_fields, llm_judge.
- Async runner over prompts × models × cases with a concurrency limit.
- SQLite results store and `llm-eval run | report | compare` CLI.
- Example suites: support-ticket classification and invoice-email extraction.
- CI: lint, tests on Python 3.11/3.12, offline example suites with a job summary.
