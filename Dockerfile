# llm-eval CLI and Streamlit dashboard, with the example suites and baselines included.
#   docker build -t llm-eval .
#   docker run --rm -v "$PWD/runs:/app/runs" llm-eval run examples/support_tickets.yaml \
#       --model keyword-baseline --model majority
#   docker run --rm -p 8501:8501 -v "$PWD/runs:/app/runs" llm-eval   # dashboard
# Real models: add --env-file .env (ANTHROPIC_API_KEY); the image itself holds no secrets.
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install ".[dashboard,anthropic]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY --from=build /install /usr/local
RUN useradd --create-home --uid 10001 evals && mkdir -p /app/runs /app/reports
WORKDIR /app
COPY examples ./examples
COPY baselines ./baselines
RUN chown -R evals:evals /app
USER evals
VOLUME ["/app/runs"]
EXPOSE 8501
ENTRYPOINT ["llm-eval"]
CMD ["dashboard", "--db", "runs/evals.db"]
