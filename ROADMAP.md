# Roadmap

Each item is one small, reviewable commit. Stack: Python 3.11+, pydantic, SQLite, Streamlit (dashboard), pytest.

## v0.1 — eval engine
- [x] Repository setup, license, roadmap
- [ ] pyproject, package layout, ruff + pytest config
- [ ] Config format (YAML): test cases, prompts, models, scorers
- [ ] Provider interface + Anthropic provider + offline mock provider
- [ ] Token usage and cost calculation per model (price table in config)
- [ ] Latency measurement and retries
- [ ] Scorers: exact match, contains, regex, JSON-schema valid
- [ ] Scorer: LLM-as-judge with rubric (optional, real provider only)
- [ ] Runner: matrix of prompts × models × cases, concurrency limit
- [ ] Results store in SQLite (runs, cases, scores, cost, latency)
- [ ] CLI: run / compare / report
- [ ] Unit tests for scorers, cost, runner (mock provider)
- [ ] Example suite: support-ticket classification
- [ ] Example suite: structured extraction

## v0.2 — dashboard and CI gate
- [ ] Streamlit dashboard: leaderboard (accuracy, cost, p50/p95 latency)
- [ ] Run-to-run diff view: which cases regressed
- [ ] Per-case drilldown with prompt and output
- [ ] CI gate: fail when accuracy drops vs baseline run
- [ ] GitHub Action example that posts a Markdown summary
- [ ] CI: lint + tests
- [ ] README with screenshots and architecture

## v0.3
- [ ] Prompt versioning with content hashes
- [ ] Export results to CSV / JSON
- [ ] Dockerfile
