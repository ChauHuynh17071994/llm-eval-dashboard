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
- [x] Streamlit dashboard: leaderboard (accuracy, cost, p50/p95 latency)
- [x] Run-to-run diff view: which cases regressed
- [x] Per-case drilldown with prompt and output
- [x] CI gate: fail when accuracy drops vs baseline run
- [x] GitHub Action example that posts a Markdown summary
- [x] CI: lint + tests
- [x] README with screenshots and architecture

## v0.3
- [ ] Prompt versioning with content hashes
  - [x] Stable content hash per prompt (system + template)
  - [x] Store the prompt hash with every result (SQLite migration, JSON baselines)
  - [ ] Flag prompts whose content changed in run comparisons and the gate
- [ ] Export results to CSV / JSON
  - [ ] Export module: one row per result (CSV) and full records (JSON)
  - [ ] `llm-eval export` CLI command
- [ ] Dockerfile
  - [ ] Image that runs the CLI and the dashboard
  - [ ] CI: build the image and run an offline suite inside it
