# Roadmap

Each item is one small, reviewable commit. Stack: Python 3.11+, pydantic, SQLite, Streamlit (dashboard), pytest.

## v0.1 — eval engine
- [x] Repository setup, license, roadmap
- [x] pyproject, package layout, ruff + pytest config
- [x] Config format (YAML): test cases, prompts, models, scorers
- [x] Provider interface + Anthropic provider + offline mock provider
- [x] Token usage and cost calculation per model (price table in config)
- [x] Latency measurement and retries
- [x] Scorers: exact match, contains, regex, JSON-schema valid
- [x] Scorer: LLM-as-judge with rubric (optional, real provider only)
- [x] Runner: matrix of prompts × models × cases, concurrency limit
- [x] Results store in SQLite (runs, cases, scores, cost, latency)
- [x] CLI: run / compare / report
- [x] Unit tests for scorers, cost, runner (mock provider)
- [x] Example suite: support-ticket classification
- [x] Example suite: structured extraction

## v0.2 — dashboard and CI gate
- [ ] Streamlit dashboard: leaderboard (accuracy, cost, p50/p95 latency)
- [ ] Run-to-run diff view: which cases regressed
- [ ] Per-case drilldown with prompt and output
- [ ] CI gate: fail when accuracy drops vs baseline run
- [ ] GitHub Action example that posts a Markdown summary
- [x] CI: lint + tests
- [ ] README with screenshots and architecture

## v0.3
- [ ] Prompt versioning with content hashes
- [ ] Export results to CSV / JSON
- [ ] Dockerfile
