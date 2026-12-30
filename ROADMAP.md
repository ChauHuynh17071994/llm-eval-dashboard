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
- [x] Prompt versioning with content hashes
  - [x] Stable content hash per prompt (system + template)
  - [x] Store the prompt hash with every result (SQLite migration, JSON baselines)
  - [x] Flag prompts whose content changed in run comparisons and the gate
- [x] Export results to CSV / JSON
  - [x] Export module: one row per result (CSV) and full records (JSON)
  - [x] `llm-eval export` CLI command
- [x] Dockerfile
  - [x] Image that runs the CLI and the dashboard
  - [x] CI: build the image and run an offline suite inside it

## v0.4 — statistics, slicing and budget gates
Small suites make accuracy deltas noisy; these items say how much a number can be trusted and where it comes from.
- [x] Wilson 95% confidence interval for accuracy in group summaries and reports
- [x] McNemar exact test on paired cases in `compare` (p-value per prompt/model group)
- [x] `gate --alpha`: only fail on drops that are statistically significant (opt-in)
- [x] Persist case tags with every result (SQLite migration, JSON baselines)
- [x] `report --by-tag`: accuracy per tag per prompt/model group
- [x] Tag the support-ticket example suite and regenerate the baselines
- [x] `llm-eval confusion`: confusion matrix for label-style suites
- [x] `gate --max-cost-increase` and `--max-p95-increase` budget checks
- [x] `similarity` scorer (difflib ratio with a threshold) for free-text answers
- [x] README: measured per-tag and confusion results
- [x] Release 0.4.0

## v0.5 — cost control and day-to-day workflow
Re-running a suite against a paid API should not pay twice for the same answer, and common chores should be one command.
- [x] Response cache: SQLite store keyed by a hash of provider, model, prompt and sampling params
- [x] `run --cache PATH`: reuse cached completions, report hits and saved cost
- [x] `run --tag` / `--case`: run only a subset of the cases
- [x] `llm-eval runs`: list stored runs with suite, label, size and accuracy
- [x] `llm-eval validate`: check a suite file and print its matrix size without calling models
- [x] Paired bootstrap 95% CI for the accuracy delta between two runs
- [x] Show the delta CI in `compare` and `gate` reports
- [x] `report --format html`: self-contained HTML report
- [x] Dashboard: filter leaderboard and cases by tag
- [x] README: document the cache, subsets and new commands with measured numbers
- [x] Release 0.5.0
