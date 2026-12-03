# Changelog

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
