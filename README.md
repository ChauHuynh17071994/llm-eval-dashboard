# llm-eval-dashboard

> **Status:** v0.5.0 — eval engine, Streamlit dashboard, CI gate, prompt versioning, export, Docker, confidence intervals, significance tests, tag slices, confusion matrix, budget gates, a response cache and workflow commands are done. Next steps are in [ROADMAP.md](ROADMAP.md).

Compare prompts and models on **accuracy, cost and latency**. Define test suites in YAML, run every prompt × model × case, store results in SQLite, and compare runs to see exactly which cases regressed.

## Problem

Changing a prompt or switching to a cheaper model is a guess unless you measure it. Teams need a small, repeatable harness that answers: *did quality drop, which cases broke, and what does each option cost per request?* — and that runs in CI without API keys.

## Features

- **YAML suites**: prompts (with optional system prompt), models, cases, scorers, price table; validated with pydantic (unknown keys, duplicate ids and missing template vars are rejected).
- **Providers**: Anthropic Messages API and a deterministic **offline mock** (keyword rules, regex extraction, simulated latency and transient failures) so tests and CI need no keys.
- **Scorers**: `exact_match`, `contains`, `regex`, `json_schema`, `json_fields` (field-level accuracy), `similarity` (difflib ratio with a threshold, for short free-text answers), and `llm_judge` (rubric, 1–5 verdict, needs a real judge model). Weighted per case.
- **Runner**: async matrix with a concurrency limit, retries with exponential backoff on 429/5xx, per-call latency and token usage.
- **Cost**: USD per call from the price table; unpriced models show `n/a`, never `$0`.
- **Store + CLI**: SQLite history; `llm-eval validate | run | runs | report | compare | gate | export | confusion` with Markdown, JSON or HTML output.
- **Dashboard** (Streamlit): leaderboard with cost per 1k cases, p50/p95 latency and a Pareto front; run-to-run compare tab with regressed/fixed cases; per-case drilldown showing the exact prompt sent, the output and each scorer's verdict.
- **CI gate**: `llm-eval gate baseline.json --max-drop 0.05` exits 1 when any prompt/model group loses more accuracy than allowed, and lists the regressed cases. `--alpha` adds an exact McNemar significance test so noisy flips on small suites do not fail the build.
- **Slicing**: cases carry `tags`; `llm-eval report --by-tag` gives accuracy and a confidence interval per tag, so a weak slice is not hidden by a good average.
- **Confusion matrix**: `llm-eval confusion suite.yaml` for label-style suites: expected × predicted counts (unknown outputs in an `(other)` column), precision, recall, F1 per label and macro F1.
- **Statistics**: Wilson 95% confidence intervals on every accuracy; in comparisons, per-group regressed/fixed counts with an exact McNemar p-value and a seeded paired bootstrap 95% CI of the accuracy delta.
- **Prompt versioning**: every result stores a 12-character content hash of the prompt (system + template). Comparisons and the gate list prompts whose text changed, so a delta is not mistaken for a model regression.
- **Export**: `llm-eval export --format csv|json` writes one row per result (per-scorer columns flattened) or the full records for pandas, spreadsheets or BI tools.
- **Response cache**: `run --cache cache.db` reuses stored completions keyed by a sha256 of provider, params, model, rendered prompt, sampling settings and case; any edit misses the cache, failed calls are never stored, and the original latency is kept so latency gates still work.
- **Workflow commands**: `llm-eval validate` checks a suite and prints its call count and which models need an API key without calling anything; `run --tag/--case` runs a subset; `llm-eval runs` lists stored runs with accuracy, cache hits and cost; `report --format html` writes a self-contained page with every failed case.
- **Docker**: one non-root image for the CLI and the dashboard, with the example suites and baselines included; CI builds it and runs a suite inside it.

## Architecture

```mermaid
flowchart LR
    Y[suite.yaml] --> C[config: pydantic Suite]
    C --> R[runner: prompts x models x cases]
    R -->|CompletionRequest| CA[(response cache)]
    CA -->|miss| P{provider}
    P --> A[Anthropic API]
    P --> M[offline mock]
    R --> S[scorers + llm_judge]
    R --> K[cost + latency]
    S --> DB[(SQLite runs.db)]
    K --> DB
    DB --> CLI[llm-eval report / compare]
    DB --> X[llm-eval export: CSV / JSON]
    DB --> T[report --by-tag / confusion]
    DB --> G[llm-eval gate vs baselines/*.json]
    ST[stats: Wilson CI, McNemar] --> T
    ST --> G
    DB --> D[Streamlit dashboard]
```

## Quickstart

```bash
pip install -e ".[dev]"          # add [anthropic] for real models
pytest -q

# offline: no API key needed
llm-eval validate examples/support_tickets.yaml   # matrix size, models needing keys
llm-eval run examples/support_tickets.yaml --model keyword-baseline --model majority
llm-eval run examples/extraction.yaml --model regex-baseline
llm-eval report --format json
llm-eval compare 1 2              # accuracy delta per prompt/model + regressed cases
llm-eval report --by-tag          # accuracy per case tag (cases can carry `tags: [...]`)
llm-eval confusion examples/support_tickets.yaml   # confusion matrix + per-label F1

# with Claude
cp .env.example .env              # fill in ANTHROPIC_API_KEY
set -a; source .env; set +a
llm-eval run examples/support_tickets.yaml --model claude-haiku --label haiku-v1
```

Results go to `runs/evals.db` (change with `--db`).

### Cache, subsets and run history

```bash
llm-eval run examples/support_tickets.yaml --cache runs/cache.db --label nightly
llm-eval run examples/support_tickets.yaml --tag implicit --case t01   # only matching cases
llm-eval runs --last 5                     # id, suite, label, size, accuracy, cached, cost
llm-eval report --format html --out reports/latest.html
```

Measured on the offline support-ticket suite (`keyword-baseline` + `majority`, 2 prompts × 2 models × 20 cases): the first `--cache` run prints `cache: 0/80 hits`, the second `cache: 80/80 hits` with identical outputs and scores. Against Claude the second line also shows the API cost the hits avoided. `--tag implicit` runs 8 of the 20 cases. The HTML report for that run is 26 KB with 42 failed-case drilldowns and no external assets.

### Export

```bash
llm-eval export --out reports/latest.csv              # latest run, one row per result
llm-eval export --run 2 --format json --out run2.json # full records with scorer details
```

CSV columns: `suite, started_at, prompt_id, prompt_hash, model_id, case_id, tags, passed, score, output, error, input_tokens, output_tokens, cost_usd, latency_ms, attempts`, then one `score.<scorer>` column per scorer. Unknown costs are empty cells, not zero.

### Docker

```bash
docker build -t llm-eval .
docker run --rm -v "$PWD/runs:/app/runs" llm-eval run examples/support_tickets.yaml \
    --model keyword-baseline --model majority
docker run --rm -p 8501:8501 -v "$PWD/runs:/app/runs" llm-eval    # dashboard on :8501
docker run --rm --env-file .env -v "$PWD/runs:/app/runs" llm-eval run examples/support_tickets.yaml \
    --model claude-haiku                                         # real model, key from .env
```

The container runs as a non-root user (uid 10001), so a bind-mounted `runs/` must be writable by it. The image holds no secrets; pass the key at run time.

### Dashboard

```bash
pip install -e ".[dashboard]"
llm-eval dashboard --db runs/evals.db     # http://localhost:8501
```

![Leaderboard](docs/dashboard-leaderboard.png)

The *Cases* tab filters to failures and shows the prompt, output and scorer details for one case. Here the offline regex baseline misses the non-ISO due date and reads the subtotal instead of the total:

![Cases drilldown](docs/dashboard-cases.png)

### Gating CI on quality

Commit a baseline run as JSON, then fail the build when a change makes it worse:

```bash
llm-eval report --suite support-tickets --format json --out baselines/support_tickets.json
# later, in CI, after `llm-eval run ...`
llm-eval gate baselines/support_tickets.json --max-drop 0.05
```

```
## Eval gate: cli-demo

FAIL: 1 group(s) dropped more than 0% accuracy

| prompt | model | base | head | delta | delta 95% CI | flips (-/+) | p (McNemar) |
|---|---|---:|---:|---:|---:|---:|---:|
| p1 | rules | 100% | 50% | -50% | -100% to +0% | 1/0 | 1.000 |

Regressed cases: 1, fixed cases: 0
- regressed: p1 / rules / c1
```

`flips (-/+)` counts the paired cases that regressed and were fixed; the exact McNemar p-value says how likely that split is if nothing really changed. With two cases a 50-point drop is still p = 1.0, which is why small suites need more cases before a delta means much. The delta CI is a paired bootstrap (2,000 resamples, fixed seed) over the cases both runs share: an interval that touches zero means the drop could be noise.

Measured example: changing the keyword baseline's fallback label from `bug` to `account` on the 20-case support-ticket suite drops accuracy from 75% to 65% for both prompts (2 regressed, 0 fixed), delta CI −25% to +0%, McNemar p = 0.50 — a real but not yet significant regression at this suite size.

Budgets sit in the same gate: `--max-cost-increase 0.1` fails when a group's total cost grows by more than 10% over the baseline (groups with unpriced models are skipped), and `--max-p95-ms 2000` fails when a group's p95 latency is above 2 s. A cheaper model that keeps accuracy passes; a prompt that doubles the token bill does not.

Add `--alpha 0.05` to fail only on drops that are also statistically significant. Use it for suites run against non-deterministic models, where a strict `--max-drop` alone fails on noise; keep the strict gate for deterministic baselines.

When a prompt's text changed between the baseline and the run, the gate report adds a "Prompts changed since base" section with the old and new content hashes.

This repo's own CI runs the offline example suites and gates them against [`baselines/`](baselines/). For your own repository, [`examples/github/llm-eval.yml`](examples/github/llm-eval.yml) runs a suite on each pull request, gates it and posts the Markdown report as a PR comment.

### Suite format

```yaml
name: support-tickets
prompts:
  - id: zero-shot
    template: "Classify this ticket: {ticket}"
models:
  - {id: claude-haiku, provider: anthropic, model: claude-haiku-4-5, max_tokens: 10}
  - {id: baseline, provider: mock, model: mock-keywords,
     params: {match_var: ticket, rules: [{pattern: refund, response: billing}], default: bug}}
pricing:
  claude-haiku-4-5: {input_per_mtok: 1.0, output_per_mtok: 5.0}
scorers:
  - type: exact_match
cases:
  - {id: t01, vars: {ticket: "I was charged twice"}, expected: billing}
```

## Results

Measured with the offline baselines (`llm-eval run ... --model <baseline>`, the same command CI runs). Claude results will be added once measured with an API key.

| suite | model | cases | accuracy | mean score |
|---|---|---:|---:|---:|
| support-tickets (20 tickets, 5 labels) | keyword-baseline | 20 | 75% | 0.750 |
| support-tickets | majority (always `bug`) | 20 | 20% | 0.200 |
| invoice-email-extraction (10 emails, 5 fields) | regex-baseline | 10 | 50% | 0.807 |

The regex baseline fails on the cases a model should handle: non-ISO dates, subtotal vs. total, and the sender address vs. the vendor name.

With 20 cases, the keyword baseline's 75% has a Wilson 95% interval of **53%–89%**: a prompt change has to move accuracy a lot before the difference is more than noise.

**By tag** (`llm-eval report --by-tag`, keyword-baseline, same for both prompts). Tags were assigned from the ticket text before measuring:

| tag | cases | accuracy | 95% CI |
|---|---:|---:|---:|
| explicit (names the topic) | 12 | 92% (11/12) | 65%–99% |
| implicit (intent must be inferred) | 8 | 50% (4/8) | 22%–78% |
| overlap (uses another queue's words) | 3 | 33% (1/3) | 6%–79% |

The 75% average hides that keyword rules only work when the customer names the topic.

**Confusion** (`llm-eval confusion examples/support_tickets.yaml --model keyword-baseline`), macro F1 **0.76**:

| expected \ predicted | account | billing | bug | feature_request | shipping |
|---|---:|---:|---:|---:|---:|
| account | 4 | 0 | 0 | 0 | 0 |
| billing | 0 | 3 | 1 | 0 | 0 |
| bug | 0 | 1 | 3 | 0 | 0 |
| feature_request | 0 | 0 | 2 | 2 | 0 |
| shipping | 0 | 0 | 1 | 0 | 3 |

`bug` is the fallback label, so it collects every ticket no rule matches: recall 0.75 but precision 0.43.

## License

MIT
