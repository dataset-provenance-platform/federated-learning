# One image for the node agent, the aggregation server and the evaluation environment.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv
WORKDIR /srv
ENV UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

FROM python:3.12-slim
WORKDIR /srv
RUN useradd --system --uid 10001 training \
    && install -d -o training /data /data/datasets /data/evaluation /data/parts /data/results
COPY --from=build /srv/.venv .venv
COPY common common
COPY training training
COPY node_agent node_agent
COPY aggregation aggregation
COPY evaluator evaluator
COPY scripts scripts
ENV PATH=/srv/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER training
EXPOSE 7000
CMD ["uvicorn", "node_agent.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "7000"]
