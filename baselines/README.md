# Baselines

Reference runs that CI gates against (`llm-eval gate`). A pull request fails if any
prompt/model group loses accuracy compared to these files.

Regenerate after an intentional change to a suite or a baseline model:

```bash
llm-eval run examples/support_tickets.yaml --model keyword-baseline --model majority --db /tmp/b.db
llm-eval report --db /tmp/b.db --suite support-tickets --format json --out baselines/support_tickets.json
llm-eval run examples/extraction.yaml --model regex-baseline --db /tmp/b.db
llm-eval report --db /tmp/b.db --suite invoice-email-extraction --format json --out baselines/extraction.json
```
